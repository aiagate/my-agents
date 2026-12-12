import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from my_agents.bus import JobRecord, WorkerCompletedEvent
from my_agents.harness import ToolRegistry, build_system_prompt
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.sandbox.cua import parse_cua_timeout_sec
from my_agents.sessions.foreground import _bash_registry, _chat

_LOG = logging.getLogger(__name__)
_WORKER_KINDS = ("cua", "research", "bash")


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
        self.registry = _bash_registry(bash_sandbox)
        self.bash_sandbox = bash_sandbox
        self.cua_runner, self.vault = cua_runner, vault
        self._tasks = set()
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
        tasks = list(self._tasks)
        for task in tasks:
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
        job = await self.bus.create_job(
            task_id or uuid4().hex[:12], kind, dict(prompt=prompt, metadata=metadata or {}, timeout_sec=timeout_sec)
        )
        task = asyncio.Task(self._run(job), loop=asyncio.get_running_loop(), eager_start=True)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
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
                    summary = await _chat(
                        self.llm,
                        [{"role": "system", "content": system}, {"role": "user", "content": args["prompt"]}],
                        self.registry,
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

    def register_tools(self, registry: ToolRegistry) -> None:
        async def dispatch(args):
            job = await self.submit(**args)
            return json.dumps({"job_id": job.job_id, "status": job.status})

        props = {
            "prompt": {"type": "string"},
            "timeout_sec": {"type": "integer", "minimum": 1},
            "metadata": {"type": "object"},
        }
        registry.register(
            "dispatch_worker",
            "Delegate a search or longer task to a background worker. Include the goal, relevant context, "
            "scope and expected result in the prompt. Workers do not inherit this conversation. "
            "Returns a job ID immediately. Reply to the user without waiting or polling. "
            "The result will arrive automatically in a later turn.",
            {
                "type": "object",
                "properties": {
                    **props,
                    "task_id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["bash", "research", "cua"]},
                },
                "required": ["kind", "prompt"],
            },
            dispatch,
        )
        if self.cua_runner is not None:
            runner = self.cua_runner

            async def cua(args):
                return (
                    await runner.run(
                        uuid4().hex[:12],
                        args["prompt"],
                        args.get("metadata"),
                        timeout_sec=parse_cua_timeout_sec(args.get("timeout_sec")),
                    )
                ).output

            registry.register(
                "run_cua",
                "Run a computer-use action.",
                {"type": "object", "properties": props, "required": ["prompt", "timeout_sec"]},
                cua,
            )
