"""Async background workers: dispatch-dir intake, isolated LLM loop, inbox result."""

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import stat
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from my_agents.bus import EventBus, JobRecord, WorkerCompletedEvent
from my_agents.config import Settings
from my_agents.harness import (
    build_env_prompt,
    compose_system_prompt,
    dispatch_tool_call,
    get_tool_specs,
)
from my_agents.llm import LLMClient
from my_agents.memory import (
    NoteDocument,
    NoteFrontMatter,
    NoteType,
    VaultAdapter,
    VaultRole,
)
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import BashOutput, BashSandbox, validate_timeout_sec

type WorkerKind = Literal["bash", "research", "cua"]

_KINDS: tuple[WorkerKind, ...] = ("bash", "research", "cua")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MAX_DISPATCH_BYTES = 64 * 1024
_INTERRUPTED_SUMMARY = "interrupted by server restart"
# Only permanent rejections remove the file; transient ones stay for a retry.
_PERMANENT_DISPATCH_ERRORS = frozenset(
    {"duplicate_task", "invalid_task", "invalid_timeout"}
)

_LOG = logging.getLogger(__name__)

_WORKER_INSTRUCTIONS = (
    "Background worker mode: complete the task using execute_bash only. "
    "Investigate or perform the work, then reply with a concise Markdown report "
    "of findings and actions. The host stores that report in 00_inbox/; never "
    "write to 10_memory/ yourself."
)


@dataclass(frozen=True, slots=True)
class BackgroundTaskSpec:
    task_id: str
    kind: WorkerKind
    prompt: str
    timeout_sec: int
    metadata: dict[str, Any] = field(default_factory=dict)


class CuaRunner(Protocol):
    async def run(
        self,
        task_id: str,
        prompt: str,
        metadata: dict[str, Any],
        timeout_sec: int,
    ) -> Result[str, AppError]: ...


def _invalid(message: str, detail: str = "") -> Err[AppError]:
    return Err(AppError("invalid_dispatch", message, detail))


def _transient(message: str, detail: str = "") -> Err[AppError]:
    return Err(AppError("dispatch_unavailable", message, detail))


@dataclass(frozen=True, slots=True)
class DrainReport:
    spawned: tuple[str, ...]
    rejected: tuple[str, ...]


def _read_dispatch_entry(dir_fd: int, name: str) -> Result[str, AppError]:
    # O_NONBLOCK keeps a FIFO from blocking the whole session on open/read.
    try:
        fd = os.open(
            name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK,
            dir_fd=dir_fd,
        )
    except OSError as exc:
        # A symlink is a permanent rejection; EMFILE/EAGAIN and friends retry.
        if exc.errno == errno.ELOOP:
            return _invalid("cannot open dispatch file", str(exc))
        return _transient("cannot open dispatch file", str(exc))
    try:
        try:
            mode = os.fstat(fd).st_mode
        except OSError as exc:
            return _transient("cannot stat dispatch file", str(exc))
        if not stat.S_ISREG(mode):
            return _invalid("dispatch entry is not a regular file")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > _MAX_DISPATCH_BYTES:
                return _invalid("dispatch file is too large")
            chunks.append(chunk)
    except OSError as exc:
        return _transient("cannot read dispatch file", str(exc))
    finally:
        os.close(fd)
    try:
        return Ok(b"".join(chunks).decode("utf-8"))
    except UnicodeDecodeError as exc:
        return _invalid("dispatch file is not UTF-8", str(exc))


def _spec_from_json(raw: str) -> Result[BackgroundTaskSpec, AppError]:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return _invalid("dispatch file is not valid JSON", str(exc))
    if not isinstance(payload, dict):
        return _invalid("dispatch payload must be a JSON object")
    task_id = payload.get("task_id")
    kind = payload.get("kind")
    prompt = payload.get("prompt")
    timeout_sec = payload.get("timeout_sec")
    metadata = payload.get("metadata", {})
    if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
        return _invalid("task_id must match [A-Za-z0-9_-]+")
    if not isinstance(kind, str) or kind not in _KINDS:
        return _invalid(f"kind must be one of {', '.join(_KINDS)}")
    if not isinstance(prompt, str) or not prompt.strip():
        return _invalid("prompt must be a non-empty string")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, int)
        or timeout_sec <= 0
    ):
        return _invalid("timeout_sec must be a positive integer")
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) for key in metadata
    ):
        return _invalid("metadata must be a JSON object")
    return Ok(
        BackgroundTaskSpec(
            task_id=task_id,
            kind=cast(WorkerKind, kind),
            prompt=prompt,
            timeout_sec=timeout_sec,
            metadata=cast(dict[str, Any], metadata),
        )
    )


def _spec_from_job(job: JobRecord) -> Result[BackgroundTaskSpec, AppError]:
    """Rebuild a spec from the SQLite payload of a queued job."""
    payload = job.payload
    prompt = payload.get("prompt")
    timeout_sec = payload.get("timeout_sec")
    metadata = payload.get("metadata", {})
    if not _TASK_ID_RE.fullmatch(job.job_id):
        return _invalid("task_id must match [A-Za-z0-9_-]+")
    if job.kind not in _KINDS:
        return _invalid(f"kind must be one of {', '.join(_KINDS)}")
    if not isinstance(prompt, str) or not prompt.strip():
        return _invalid("prompt must be a non-empty string")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, int)
        or timeout_sec <= 0
    ):
        return _invalid("timeout_sec must be a positive integer")
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) for key in metadata
    ):
        return _invalid("metadata must be a JSON object")
    return Ok(
        BackgroundTaskSpec(
            task_id=job.job_id,
            kind=cast(WorkerKind, job.kind),
            prompt=prompt,
            timeout_sec=timeout_sec,
            metadata=cast(dict[str, Any], metadata),
        )
    )


def _discard_entry(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except OSError:
        pass


def _build_note(spec: BackgroundTaskSpec, result: str) -> NoteDocument:
    today = date.today().isoformat()
    note_type: NoteType = "reference" if spec.kind == "research" else "project"
    # task_id is already path-safe; the digest keeps truncated ids from colliding.
    digest = hashlib.sha256(spec.task_id.encode("utf-8")).hexdigest()[:12]
    return NoteDocument(
        frontmatter=NoteFrontMatter(
            id=f"{today}-worker-{spec.task_id[:12]}-{digest}",
            type=note_type,
            area="background",
            status="unmerged",
            created=today,
            source=f"worker:{spec.kind}",
        ),
        body=result.strip(),
    )


class BackgroundWorkerManager:
    def __init__(
        self,
        settings: Settings,
        bus: EventBus,
        llm_client: LLMClient,
        sandbox: BashSandbox,
        vault: VaultAdapter,
        *,
        cua_runner: CuaRunner | None = None,
        max_worker_rounds: int = 10,
        max_concurrent: int = 8,
    ) -> None:
        if vault.role != VaultRole.SESSION:
            raise ValueError("background workers require a session-role vault")
        if (
            isinstance(max_worker_rounds, bool)
            or not isinstance(max_worker_rounds, int)
            or max_worker_rounds < 1
        ):
            raise ValueError("max_worker_rounds must be a positive integer")
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise ValueError("max_concurrent must be a positive integer")
        self._settings = settings
        self._bus = bus
        self._llm = llm_client
        self._sandbox = sandbox
        self._vault = vault
        self._cua_runner = cua_runner
        self._max_worker_rounds = max_worker_rounds
        self._max_concurrent = max_concurrent
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._pending: deque[BackgroundTaskSpec] = deque()
        self._accepting: bool = True
        self._env_prompt = build_env_prompt(
            sandbox.agent_workspace_path,
            sandbox.agent_workspace_path / "history.json",
            sandbox.agent_vault_path,
            dispatch_enabled=False,
        )

    async def spawn(self, spec: BackgroundTaskSpec) -> Result[str, AppError]:
        if not self._accepting:
            return Err(AppError("shutting_down", "workers are shutting down"))
        prompt = spec.prompt
        kind = spec.kind
        task_id = spec.task_id
        if not isinstance(prompt, str) or not prompt.strip():
            return Err(AppError("invalid_task", "prompt must be a non-empty string"))
        if not isinstance(kind, str) or kind not in _KINDS:
            return Err(
                AppError("invalid_task", f"kind must be one of {', '.join(_KINDS)}")
            )
        if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
            return Err(AppError("invalid_task", "task_id must match [A-Za-z0-9_-]+"))
        checked_timeout = validate_timeout_sec(
            spec.timeout_sec, self._settings.max_bash_timeout_sec
        )
        if isinstance(checked_timeout, Err):
            return checked_timeout

        self._prune_tasks()
        if task_id in self._tasks or any(
            queued.task_id == task_id for queued in self._pending
        ):
            return Err(
                AppError("duplicate_task", f"task is already accepted: {task_id}")
            )
        existing = await self._bus.get_job(task_id)
        if isinstance(existing, Ok):
            return Err(AppError("duplicate_task", f"task already exists: {task_id}"))

        # Persist before starting: a queued job survives a crash or a restart.
        created = await self._bus.create_job(
            task_id,
            kind,
            payload={
                "prompt": spec.prompt,
                "timeout_sec": spec.timeout_sec,
                "metadata": spec.metadata,
            },
            status="queued",
        )
        if isinstance(created, Err):
            return created
        self._enqueue_or_start(spec)
        return Ok(task_id)

    def stop_accepting(self) -> None:
        self._accepting = False

    def _enqueue_or_start(self, spec: BackgroundTaskSpec) -> None:
        if (
            not self._accepting
            or len(self._tasks) >= self._max_concurrent
            or self._pending
        ):
            self._pending.append(spec)
            return
        self._start(spec)

    def _start(self, spec: BackgroundTaskSpec) -> None:
        task = asyncio.create_task(self._run_worker(spec))
        self._tasks[spec.task_id] = task
        task.add_done_callback(
            lambda _finished, task_id=spec.task_id: self._task_finished(task_id)
        )

    def _task_finished(self, task_id: str) -> None:
        self._tasks.pop(task_id, None)
        self._start_pending()

    def _start_pending(self) -> None:
        if not self._accepting:
            return
        self._prune_tasks()
        while self._pending and len(self._tasks) < self._max_concurrent:
            self._start(self._pending.popleft())

    async def recover_on_startup(self, dispatch_dir: Path) -> Result[None, AppError]:
        jobs = await self._bus.list_jobs()
        if isinstance(jobs, Err):
            return jobs
        for job in jobs.value:
            if job.status == "running":
                # Never replay an interrupted worker: its side effects may be partial.
                updated = await self._bus.update_job(
                    job.job_id,
                    status="failed",
                    result_summary=_INTERRUPTED_SUMMARY,
                )
                if isinstance(updated, Err):
                    _LOG.warning(
                        "failed to mark %s failed: %s", job.job_id, updated.error
                    )
                    return updated
                await self._publish_completion(
                    job.job_id, job.kind, "failed", _INTERRUPTED_SUMMARY
                )
            elif job.status == "queued":
                self._prune_tasks()
                if job.job_id in self._tasks or any(
                    queued.task_id == job.job_id for queued in self._pending
                ):
                    continue
                restored = _spec_from_job(job)
                if isinstance(restored, Err):
                    await self._fail_queued_job(job, restored.error)
                    continue
                self._enqueue_or_start(restored.value)
        drained = await self.drain_dispatch_dir(dispatch_dir)
        if isinstance(drained, Err):
            return drained
        return Ok(None)

    async def _fail_queued_job(self, job: JobRecord, error: AppError) -> None:
        summary = f"{error.code}: {error.message}"
        updated = await self._bus.update_job(
            job.job_id, status="failed", result_summary=summary
        )
        if isinstance(updated, Err):
            _LOG.warning("failed to mark %s failed: %s", job.job_id, updated.error)
        await self._publish_completion(job.job_id, job.kind, "failed", summary)

    async def _publish_completion(
        self, task_id: str, kind: str, status: str, summary: str
    ) -> None:
        published = await self._bus.publish(
            WorkerCompletedEvent(
                task_id=task_id,
                kind=kind,
                status=status,
                summary=summary,
                inbox_path="",
            )
        )
        if isinstance(published, Err):
            _LOG.warning(
                "failed to publish completion for %s: %s", task_id, published.error
            )

    async def drain_dispatch_dir(
        self, dispatch_dir: Path
    ) -> Result[DrainReport, AppError]:
        try:
            dir_fd = os.open(
                dispatch_dir,
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
            )
        except FileNotFoundError:
            return Ok(DrainReport((), ()))
        except OSError as exc:
            return Err(
                AppError(
                    "invalid_dispatch_dir",
                    "cannot open dispatch directory",
                    str(exc),
                )
            )

        spawned: list[str] = []
        rejected: list[str] = []
        try:
            try:
                names = sorted(
                    name for name in os.listdir(dir_fd) if name.endswith(".json")
                )
            except OSError as exc:
                return Err(
                    AppError(
                        "invalid_dispatch_dir", "cannot list dispatch dir", str(exc)
                    )
                )
            for name in names:
                raw = _read_dispatch_entry(dir_fd, name)
                parsed = _spec_from_json(raw.value) if isinstance(raw, Ok) else raw
                if isinstance(parsed, Err):
                    if parsed.error.code == "dispatch_unavailable":
                        _LOG.warning(
                            "dispatch file %s will be retried: %s", name, parsed.error
                        )
                        continue
                    _discard_entry(dir_fd, name)
                    rejected.append(name)
                    continue
                accepted = await self.spawn(parsed.value)
                if isinstance(accepted, Ok):
                    _discard_entry(dir_fd, name)
                    spawned.append(accepted.value)
                elif accepted.error.code in _PERMANENT_DISPATCH_ERRORS:
                    _discard_entry(dir_fd, name)
                    rejected.append(name)
                # Transient failures (e.g. shutting_down) keep the file for a retry.
            return Ok(DrainReport(tuple(spawned), tuple(rejected)))
        finally:
            os.close(dir_fd)

    async def wait_all(self) -> None:
        while True:
            self._prune_tasks()
            self._start_pending()
            if not self._tasks:
                return
            await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)

    async def stop(self) -> None:
        self.stop_accepting()
        for spec in self._pending:
            cancelled = await self._bus.update_job(spec.task_id, status="cancelled")
            if isinstance(cancelled, Err):
                _LOG.warning(
                    "failed to mark %s cancelled: %s", spec.task_id, cancelled.error
                )
        self._pending.clear()
        while self._tasks:
            tasks = list(self._tasks.items())
            for _, task in tasks:
                task.cancel()
            await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)
            self._prune_tasks()
            # A task cancelled before its first step never reaches _run_worker.
            for task_id, _ in tasks:
                job = await self._bus.get_job(task_id)
                if isinstance(job, Ok) and job.value.status in ("queued", "running"):
                    cancelled = await self._bus.update_job(task_id, status="cancelled")
                    if isinstance(cancelled, Err):
                        _LOG.warning(
                            "failed to mark %s cancelled: %s",
                            task_id,
                            cancelled.error,
                        )
        self._tasks.clear()

    def _prune_tasks(self) -> None:
        self._tasks = {
            task_id: task for task_id, task in self._tasks.items() if not task.done()
        }

    async def _run_worker(self, spec: BackgroundTaskSpec) -> None:
        try:
            started = await self._bus.update_job(spec.task_id, status="running")
            if isinstance(started, Err):
                # Fail closed: never run side effects for a job still marked queued.
                _LOG.warning(
                    "failed to mark %s running: %s", spec.task_id, started.error
                )
                await self._publish_completion(
                    spec.task_id,
                    spec.kind,
                    "failed",
                    f"{started.error.code}: {started.error.message}",
                )
                return
            result = await self._execute(spec)
            if isinstance(result, Err):
                await self._fail(spec, result.error)
                return

            note = _build_note(spec, result.value)
            appended = self._vault.append_inbox(note.frontmatter.id, note)
            if isinstance(appended, Err):
                await self._fail(spec, appended.error)
                return
            summary = result.value.strip()
            updated = await self._bus.update_job(
                spec.task_id,
                status="completed",
                result_summary=summary,
                inbox_path=str(appended.value),
            )
            if isinstance(updated, Err):
                _LOG.warning(
                    "failed to mark %s completed: %s", spec.task_id, updated.error
                )
            published = await self._bus.publish(
                WorkerCompletedEvent(
                    task_id=spec.task_id,
                    kind=spec.kind,
                    status="completed",
                    summary=summary,
                    inbox_path=str(appended.value),
                )
            )
            if isinstance(published, Err):
                _LOG.warning(
                    "failed to publish completion for %s: %s",
                    spec.task_id,
                    published.error,
                )
        except asyncio.CancelledError:
            cancelled = await asyncio.shield(
                self._bus.update_job(spec.task_id, status="cancelled")
            )
            if isinstance(cancelled, Err):
                _LOG.warning(
                    "failed to mark %s cancelled: %s", spec.task_id, cancelled.error
                )
            raise
        except Exception as exc:  # a worker crash must become a failed job
            _LOG.exception("background worker %s crashed", spec.task_id)
            await self._fail(spec, AppError("worker_crashed", str(exc)))

    async def _fail(self, spec: BackgroundTaskSpec, error: AppError) -> None:
        summary = f"{error.code}: {error.message}"
        updated = await self._bus.update_job(
            spec.task_id, status="failed", result_summary=summary
        )
        if isinstance(updated, Err):
            _LOG.warning("failed to mark %s failed: %s", spec.task_id, updated.error)
        published = await self._bus.publish(
            WorkerCompletedEvent(
                task_id=spec.task_id,
                kind=spec.kind,
                status="failed",
                summary=summary,
                inbox_path="",
            )
        )
        if isinstance(published, Err):
            _LOG.warning(
                "failed to publish failure for %s: %s", spec.task_id, published.error
            )

    async def _execute(self, spec: BackgroundTaskSpec) -> Result[str, AppError]:
        if spec.kind == "cua":
            if self._cua_runner is None:
                return Err(AppError("cua_unavailable", "no CUA runner is configured"))
            return await self._cua_runner.run(
                spec.task_id, spec.prompt, spec.metadata, spec.timeout_sec
            )
        return await self._run_bash_worker(spec)

    async def _run_bash_worker(self, spec: BackgroundTaskSpec) -> Result[str, AppError]:
        loaded = self._vault.read_memory_index()
        memory = loaded.value if isinstance(loaded, Ok) else None
        system_prompt = compose_system_prompt(
            f"{self._env_prompt}\n\n{_WORKER_INSTRUCTIONS}", memory
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": spec.prompt},
        ]
        for _ in range(self._max_worker_rounds):
            result = await self._llm.chat(messages=messages, tools=get_tool_specs())
            if isinstance(result, Err):
                return result
            response = result.value
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
            }
            if response.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in response.tool_calls
                ]
            messages.append(assistant)
            if not response.tool_calls:
                return Ok(response.content.strip() or "(worker produced no output)")

            for call in response.tool_calls:
                tool_result = await dispatch_tool_call(call, self._sandbox)
                if isinstance(tool_result, Err):
                    content = f"{tool_result.error.code}: {tool_result.error.message}"
                else:
                    output: BashOutput = tool_result.value
                    content = json.dumps(
                        {
                            "stdout": output.stdout,
                            "stderr": output.stderr,
                            "exit_code": output.exit_code,
                            "timed_out": output.timed_out,
                            "elapsed_sec": round(output.elapsed_sec, 3),
                        },
                        ensure_ascii=False,
                    )
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": content}
                )
        return Err(
            AppError(
                "max_worker_rounds",
                f"worker exceeded {self._max_worker_rounds} tool rounds",
            )
        )
