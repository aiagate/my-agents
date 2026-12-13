import asyncio
import json
import logging
from collections.abc import Callable
from time import monotonic
from typing import Any
from uuid import uuid4

from my_agents.bus import JobRecord, WorkerCompletedEvent
from my_agents.harness import ToolRegistry, build_system_prompt
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.sandbox.cua import parse_cua_timeout_sec
from my_agents.sessions.foreground import _bash_registry, _chat

_LOG = logging.getLogger(__name__)
_WORKER_KINDS = ("general", "cua")


def _job_timeout_sec(kind: str, timeout_sec: int | None) -> int | None:
    """No fixed ceiling: only positivity is enforced, per call."""
    if timeout_sec is None:
        if kind == "cua":
            raise ValueError("timeout_sec is required for cua jobs")
        return None
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int) or timeout_sec <= 0:
        raise ValueError("timeout_sec must be a positive integer")
    return timeout_sec


class BackgroundWorkerManager:
    def __init__(self, bus, settings, llm, bash_sandbox, cua_runner=None, vault=None):
        self.bus, self.settings, self.llm = bus, settings, llm
        self.bash_sandbox = bash_sandbox
        self.cua_runner, self.vault = cua_runner, vault
        self._tasks: dict[str, tuple[asyncio.Task, float]] = {}
        self.on_status: Callable[[JobRecord, str], None] | None = None

    def _notify_status(self, job: JobRecord) -> None:
        if self.on_status is not None:
            try:
                self.on_status(job, job.status)
            except Exception:
                _LOG.exception("worker status observer failed")

    async def start(self) -> None:
        pass  # Workers start on submission.

    async def stop(self) -> None:
        tasks = [task for task, _ in self._tasks.values()]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def submit(
        self,
        kind: str,
        prompt: str,
        *,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> JobRecord:
        if kind not in _WORKER_KINDS:
            raise ValueError(f"unknown worker kind: {kind}")
        timeout_sec = _job_timeout_sec(kind, timeout_sec)
        payload: dict[str, Any] = {"prompt": prompt, "timeout_sec": timeout_sec}
        if kind == "cua":
            payload["metadata"] = metadata or {}
        elif metadata is not None:
            raise ValueError("metadata is only supported for cua jobs; include task context in prompt")
        job = await self.bus.create_job(task_id or uuid4().hex[:12], kind, payload)
        started = monotonic()
        task = asyncio.Task(self._run(job), loop=asyncio.get_running_loop(), eager_start=True)
        self._tasks[job.job_id] = task, started
        task.add_done_callback(lambda _: self._tasks.pop(job.job_id))
        return job

    async def _run(self, job):
        args = job.payload
        try:
            self._notify_status(await self.bus.update_job(job.job_id, status="running"))
            async with asyncio.timeout(args["timeout_sec"]):
                if job.kind == "cua":
                    if self.cua_runner is None:
                        raise RuntimeError("CUA is not configured")
                    summary = (
                        await self.cua_runner.run(
                            job.job_id,
                            args["prompt"],
                            args["metadata"],
                            timeout_sec=parse_cua_timeout_sec(args["timeout_sec"]),
                        )
                    ).output
                else:
                    # Same resolution as the foreground: the sandbox, not settings alone.
                    workspace_path, vault_path = resolve_agent_paths(self.bash_sandbox, self.settings)
                    system = build_system_prompt(
                        workspace_path,
                        vault_path,
                        notes=self.vault.read_prompt_notes(foreground=False) if self.vault else {},
                        foreground=False,
                        can_dispatch=False,
                    )
                    registry = _bash_registry(self.bash_sandbox)
                    self._register_cua(registry, job.job_id)
                    summary = await _chat(
                        self.llm,
                        [{"role": "system", "content": system}, {"role": "user", "content": args["prompt"]}],
                        registry,
                    )
            status = "completed"
        except asyncio.CancelledError:
            self._notify_status(await self.bus.update_job(job.job_id, status="cancelled"))
            raise
        except Exception as exc:
            status, summary = "failed", f"{type(exc).__name__}: {exc}"
        self._notify_status(await self.bus.update_job(job.job_id, status=status, result_summary=summary))
        await self.bus.publish(WorkerCompletedEvent(task_id=job.job_id, kind=job.kind, status=status, summary=summary))

    async def get_job(self, task_id: str) -> JobRecord | None:
        try:
            return await self.bus.get_job(task_id)
        except KeyError:
            return None

    async def list_jobs(self, status=None) -> list[JobRecord]:
        return await self.bus.list_jobs(status)

    async def running_workers(self) -> list[dict[str, Any]]:
        workers = []
        for job in await self.list_jobs(status="running"):
            active = self._tasks.get(job.job_id)
            if active is None or active[0].done():
                continue
            workers.append(
                {
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "prompt": job.payload["prompt"],
                    "elapsed_sec": int(monotonic() - active[1]),
                }
            )
        return workers

    async def stop_worker(self, job_id: str) -> dict[str, str]:
        active = self._tasks.get(job_id)
        if active is None or active[0].done():
            return {"job_id": job_id, "status": "not_running"}
        task, _ = active
        if not task.cancelling():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return {"job_id": job_id, "status": (await self.bus.get_job(job_id)).status}

    def register_tools(self, registry: ToolRegistry) -> None:
        async def dispatch(args):
            if "task_id" in args:
                raise ValueError("job IDs are assigned automatically")
            job = await self.submit(
                args.get("kind", "general"),
                args["prompt"],
                timeout_sec=args.get("timeout_sec"),
                metadata=args.get("metadata"),
            )
            return json.dumps({"job_id": job.job_id, "status": job.status})

        registry.register(
            "dispatch_worker",
            "Start a background worker. Defaults to general with no overall deadline. "
            "Use cua for a standalone computer action with a required timeout.",
            {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "timeout_sec": {"type": "integer", "minimum": 1},
                    "kind": {"type": "string", "enum": list(_WORKER_KINDS)},
                },
                "required": ["prompt"],
                "if": {"required": ["kind"], "properties": {"kind": {"const": "cua"}}},
                "then": {"properties": {"metadata": {"type": "object"}}, "required": ["timeout_sec"]},
                "else": {"properties": {"metadata": False}},
            },
            dispatch,
        )
        registry.register(
            "list_workers",
            "List running jobs with their IDs, instructions and elapsed seconds.",
            {"type": "object", "properties": {}},
            lambda args: self.running_workers(),
        )
        registry.register(
            "stop_worker",
            "Cancel one running job by ID. Actions already performed cannot be undone.",
            {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
            lambda args: self.stop_worker(args["job_id"]),
        )
        self._register_cua(registry)

    def _register_cua(self, registry: ToolRegistry, job_id: str | None = None) -> None:
        runner = self.cua_runner
        if runner is None:
            return

        async def cua(args):
            result = await runner.run(
                job_id or uuid4().hex[:12],
                args["prompt"],
                args.get("metadata"),
                timeout_sec=parse_cua_timeout_sec(args.get("timeout_sec")),
            )
            return result.output

        registry.register(
            "run_cua",
            "Run a computer-use action through the approval gate.",
            {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "timeout_sec": {"type": "integer", "minimum": 1},
                    "metadata": {"type": "object"},
                },
                "required": ["prompt", "timeout_sec"],
            },
            cua,
        )
