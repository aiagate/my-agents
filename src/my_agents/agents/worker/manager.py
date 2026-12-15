import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

from pydantic_ai import Agent, FunctionToolset, ModelRetry, UsageLimits

from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.tool import approval_hooks, approval_tools
from my_agents.events.models import WorkerCompletedEvent
from my_agents.execution.approval import ApprovalGate
from my_agents.validation import NonEmpty, Timeout

from .jobs import JobRecord, JobStore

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
    def __init__(
        self,
        publish: Callable[[WorkerCompletedEvent], Awaitable[None]],
        harness: AgentHarness,
        llm,
        *,
        jobs: JobStore,
        approval_gate: ApprovalGate | None = None,
    ):
        self.publish, self.harness, self.jobs = publish, harness, jobs
        tools = [harness.tools()]
        if approval_gate is not None:
            tools.append(approval_tools(approval_gate))
        self.agent = Agent(llm, toolsets=tools)
        self._tasks: dict[str, tuple[asyncio.Task, float]] = {}
        self.on_status: Callable[[JobRecord, str], None] | None = None

    def _notify_status(self, job: JobRecord) -> None:
        if self.on_status is not None:
            try:
                self.on_status(job, job.status)
            except Exception:
                _LOG.exception("worker status observer failed")

    async def start(self) -> None:
        await self.jobs.start()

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
        job = await self.jobs.create_job(task_id or uuid4().hex[:12], kind, payload)
        started = monotonic()
        task = asyncio.Task(self._run(job), loop=asyncio.get_running_loop(), eager_start=True)
        self._tasks[job.job_id] = task, started
        task.add_done_callback(lambda _: self._tasks.pop(job.job_id))
        return job

    async def _execute(self, job: JobRecord) -> str:
        args = job.payload
        if job.kind == "cua":
            return await self.harness.run_cua(job.job_id, args["prompt"], args["metadata"], args["timeout_sec"])
        with Agent.parallel_tool_call_execution_mode("sequential"):
            result = await self.agent.run(
                args["prompt"],
                instructions=self.harness.instructions(foreground=False, can_dispatch=False),
                toolsets=self.harness.web_tools(),
                run_id=job.job_id,
                capabilities=[approval_hooks()],
                usage_limits=UsageLimits(request_limit=None),
            )
        return result.output

    async def _run(self, job: JobRecord) -> None:
        try:
            self._notify_status(await self.jobs.update_job(job.job_id, status="running"))
            async with asyncio.timeout(job.payload["timeout_sec"]):
                summary = await self._execute(job)
            status = "completed"
        except asyncio.CancelledError:
            self._notify_status(await self.jobs.update_job(job.job_id, status="cancelled"))
            raise
        except Exception as exc:
            status, summary = "failed", f"{type(exc).__name__}: {exc}"
        self._notify_status(await self.jobs.update_job(job.job_id, status=status, result_summary=summary))
        await self.publish(WorkerCompletedEvent(task_id=job.job_id, kind=job.kind, status=status, summary=summary))

    async def get_job(self, task_id: str) -> JobRecord | None:
        try:
            return await self.jobs.get_job(task_id)
        except KeyError:
            return None

    async def list_jobs(self, status=None) -> list[JobRecord]:
        return await self.jobs.list_jobs(status)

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
        return {"job_id": job_id, "status": (await self.jobs.get_job(job_id)).status}

    def toolset(self) -> FunctionToolset:
        tools = FunctionToolset()

        @tools.tool_plain
        async def dispatch_worker(
            prompt: NonEmpty,
            kind: Literal["general", "cua"] = "general",
            timeout_sec: Timeout | None = None,
            metadata: dict | None = None,
        ) -> dict:
            """Start a worker. Only cua accepts metadata and requires a timeout. General defaults to no deadline.

            Use cua for live browsing in dedicated persistent Chrome. Describe the goal and relevant page context.
            CUA handles its own approvals for consequential actions. Routine browsing, form preparation and screenshots
            are delegated. Never include secrets or retry a denial."""
            try:
                job = await self.submit(kind, prompt, timeout_sec=timeout_sec, metadata=metadata)
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            return {"job_id": job.job_id, "status": job.status}

        tools.add_function(
            self.running_workers, name="list_workers", description="List active workers and elapsed time."
        )
        tools.add_function(self.stop_worker, description="Cancel one worker by ID. Completed actions cannot be undone.")
        return tools
