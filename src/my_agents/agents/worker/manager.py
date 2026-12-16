import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import monotonic, time
from typing import Any, Literal
from uuid import uuid4

from pydantic_ai import Agent, FunctionToolset, ModelRetry, RunContext, UsageLimits
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, ToolReturn, ToolReturnPart

from my_agents import recovery, timing
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.tool import approval_hooks, approval_tools
from my_agents.events.models import WorkerCompletedEvent
from my_agents.execution.approval import ApprovalGate
from my_agents.validation import NonEmpty, Timeout

from .jobs import JobRecord, JobStore

_LOG = logging.getLogger(__name__)
_WORKER_KINDS = ("general", "cua")


def _worker_timing(job: JobRecord) -> dict[str, Any]:
    worker_id = timing.public_id(job.job_id)
    parent_raw = job.payload.get("parent")
    parent = parent_raw[5:] if isinstance(parent_raw, str) and parent_raw.startswith("turn:") else None
    parent_id = timing.public_id(parent)
    return {
        "request_id": parent_id or worker_id,
        "worker_id": worker_id,
        "parent_id": parent_id,
    }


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
        self.gate = approval_gate or (harness.cua.gate if harness.cua else None)
        self.agent = Agent(llm, toolsets=tools)
        self.agent.instrument = timing.INSTRUMENTATION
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
        for event in self.jobs.unpublished():
            await self._finish(event)
        for status in ("running", "queued"):
            for job in await self.jobs.list_jobs(status):
                if job.kind in _WORKER_KINDS and job.job_id not in self._tasks:
                    self._launch(job)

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
        dispatch_id: str | None = None,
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
        if parent := recovery.current.get():
            payload.update(parent=parent.owner, dispatch_id=dispatch_id)
            if parent.data.get("resuming"):
                previous_jobs = await self.list_jobs()
                for previous in previous_jobs:
                    if (
                        previous.payload.get("parent") == parent.owner
                        and dispatch_id is not None
                        and previous.payload.get("dispatch_id") == dispatch_id
                    ):
                        return previous
                for previous in previous_jobs:
                    if (
                        previous.payload.get("parent") == parent.owner
                        and previous.kind == kind
                        and previous.payload["prompt"] == prompt
                        and previous.payload.get("metadata") == payload.get("metadata")
                        and previous.payload.get("timeout_sec") == timeout_sec
                        and previous.status in ("queued", "running", "completed")
                    ):
                        return previous
        job = await self.jobs.create_job(task_id or uuid4().hex[:12], kind, payload)
        self._launch(job)
        return job

    def _launch(self, job: JobRecord) -> None:
        started = monotonic()
        task = asyncio.Task(self._run(job), loop=asyncio.get_running_loop(), eager_start=True)
        self._tasks[job.job_id] = task, started
        task.add_done_callback(lambda _: self._tasks.pop(job.job_id))

    async def _execute(self, job: JobRecord, owner: recovery.Checkpoint) -> str:
        args = job.payload
        state = owner.data
        resuming = job.status == "running"
        if state.get("denied"):
            raise PermissionError("Approval denied. Stop and do not retry.")
        if job.kind == "cua":
            if "browser_result" in state:
                return state["browser_result"]
            return await self.harness.run_cua(job.job_id, args["prompt"], args["metadata"], args["timeout_sec"])
        if state.get("approval") and (not self.gate or not await self.gate.resume(owner)):
            raise PermissionError("Approval denied or unavailable. Stop and do not retry.")

        history = ModelMessagesTypeAdapter.validate_json(state.get("messages", "[]"))
        # Keep the stable job ID for approvals. Restored messages belong to the previous run.
        for message in history:
            message.run_id = None
        if history and isinstance(last := history[-1], ModelResponse):
            if not last.tool_calls and last.text:
                return last.text
            results = state.get("results", {})
            history.append(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            c.tool_name, results.get(c.tool_call_id, "interrupted: outcome unknown"), c.tool_call_id
                        )
                        for c in last.tool_calls
                    ]
                )
            )

        async def save_history(ctx, messages):
            nonlocal history
            history = list(messages)
            owner.save(messages=ModelMessagesTypeAdapter.dump_json(history).decode(), results={})
            return messages

        def response_received(response):
            owner.save(messages=ModelMessagesTypeAdapter.dump_json([*history, response]).decode(), results={})

        async def tool_finished(ctx, *, call, tool_def, args, result):
            value = result.return_value if isinstance(result, ToolReturn) else result
            owner.save(
                results={
                    **state.get("results", {}),
                    call.tool_call_id: ToolReturnPart(call.tool_name, value, call.tool_call_id).model_response_str(),
                }
            )
            return result

        timing_fields = _worker_timing(job)
        instructions = self.harness.instructions(foreground=False, can_dispatch=False)
        if resuming:
            instructions += "\n" + owner.instructions()
        with Agent.parallel_tool_call_execution_mode("sequential"):
            result = await self.agent.run(
                None if history else args["prompt"],
                message_history=history,
                instructions=instructions,
                toolsets=self.harness.web_tools(),
                run_id=job.job_id,
                capabilities=[
                    approval_hooks(response_received, process_history=save_history, after_tool_execute=tool_finished),
                    timing.supplement(),
                ],
                usage_limits=UsageLimits(request_limit=None),
                metadata=timing.span_metadata(actor="worker", **timing_fields),
            )
        return result.output

    async def _run(self, job: JobRecord) -> None:
        owner = self.jobs.checkpoint(job.job_id)
        timing_fields = _worker_timing(job)
        resumed = job.status == "running"
        with timing.measure("worker", resumed=resumed, **timing_fields) as item:
            try:
                # Retain the caller's timeout across restarts.
                timeout = job.payload["timeout_sec"]
                if timeout is not None:
                    deadline = owner.data.get("deadline", time() + timeout)
                    owner.save(deadline=deadline)
                    timeout = deadline - time()
                    if timeout <= 0:
                        raise TimeoutError
                owner.save(resuming=job.status == "running")
                self._notify_status(await self.jobs.update_job(job.job_id, status="running"))
                with owner.activate():
                    async with asyncio.timeout(timeout):
                        summary = await self._execute(job, owner)
                status = "completed"
            except Exception as exc:
                status, summary = "failed", f"{type(exc).__name__}: {exc}"
            if status != "completed":
                item.mark("failed")
            event = WorkerCompletedEvent(
                task_id=job.job_id,
                kind=job.kind,
                status=status,
                summary=summary,
                denied=owner.data.get("denied", False),
            )
            owner.save(completion=event.model_dump())
            await self._finish(
                event,
                origin_request_id=timing_fields["request_id"],
                parent_id=timing_fields["parent_id"],
            )

    async def _finish(
        self, event: WorkerCompletedEvent, *, origin_request_id: str | None = None, parent_id: str | None = None
    ) -> None:
        worker_id = timing.public_id(event.task_id)
        fields = {
            "request_id": origin_request_id or worker_id,
            "worker_id": worker_id,
            "parent_id": parent_id,
            "event_id": timing.public_id(event.event_id),
            "event_type": event.event_type,
        }
        with timing.measure("worker_finish", **fields) as item:
            if event.status != "completed":
                item.mark("failed")
            # Keep the same event ID across a crash on either side of publication.
            status = "completed" if event.status == "completed" else "failed"
            previous = await self.jobs.get_job(event.task_id)
            updated = await self.jobs.update_job(event.task_id, status=status, result_summary=event.summary)
            if previous.status not in ("completed", "failed"):
                self._notify_status(updated)
            await self.publish(event)
            self.jobs.checkpoint(event.task_id).clear()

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
        self._notify_status(await self.jobs.update_job(job_id, status="cancelled"))
        self.jobs.checkpoint(job_id).clear()
        if not task.cancelling():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return {"job_id": job_id, "status": (await self.jobs.get_job(job_id)).status}

    def toolset(self) -> FunctionToolset:
        tools = FunctionToolset()

        @tools.tool
        async def dispatch_worker(
            ctx: RunContext,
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
                job = await self.submit(
                    kind, prompt, timeout_sec=timeout_sec, metadata=metadata, dispatch_id=ctx.tool_call_id
                )
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            return {"job_id": job.job_id, "status": job.status}

        tools.add_function(
            self.running_workers, name="list_workers", description="List active workers and elapsed time."
        )
        tools.add_function(self.stop_worker, description="Cancel one worker by ID. Completed actions cannot be undone.")
        return tools
