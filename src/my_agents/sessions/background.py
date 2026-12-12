import asyncio
import json
from typing import Any
from uuid import uuid4

from my_agents.bus import JobRecord, WorkerCompletedEvent
from my_agents.harness import ToolRegistry, build_system_prompt
from my_agents.sessions.foreground import _bash_registry, _chat


class BackgroundWorkerManager:
    def __init__(self, bus, settings, llm, bash_sandbox, cua_runner=None, vault=None):
        self.bus, self.settings, self.llm = bus, settings, llm
        self.registry = _bash_registry(bash_sandbox)
        self.cua_runner, self.vault = cua_runner, vault
        self._tasks = set()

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
        if kind not in ("cua", "research", "bash"):
            raise ValueError(f"unknown worker kind: {kind}")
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
            await self.bus.update_job(job.job_id, status="running")
            async with asyncio.timeout(args["timeout_sec"]):
                if job.kind == "cua":
                    if self.cua_runner is None:
                        raise RuntimeError("CUA is not configured")
                    summary = (await self.cua_runner.run(job.job_id, **args)).output
                else:
                    system = build_system_prompt(
                        self.settings.workspace_path,
                        self.settings.obsidian_vault_path,
                        self.vault.read_memory_index() if self.vault else "",
                    )
                    summary = await _chat(
                        self.llm,
                        [{"role": "system", "content": system}, {"role": "user", "content": args["prompt"]}],
                        self.registry,
                    )
            status = "completed"
        except asyncio.CancelledError:
            await self.bus.update_job(job.job_id, status="cancelled")
            raise
        except Exception as exc:
            status, summary = "failed", f"{type(exc).__name__}: {exc}"
        await self.bus.update_job(job.job_id, status=status, result_summary=summary)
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
            "Run a background task.",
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

            async def cua(args):
                return (await self.cua_runner.run(uuid4().hex[:12], **args)).output

            registry.register(
                "run_cua",
                "Run a computer-use action.",
                {"type": "object", "properties": props, "required": ["prompt"]},
                cua,
            )
