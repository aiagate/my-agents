"""SSE subscription to the current foreground session. Reconnects start from a full snapshot."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

from ag_ui import core
from ag_ui.encoder import EventEncoder

from my_agents.bus import ApprovalRequestEvent, JobRecord
from my_agents.harness import HistoryError
from my_agents.sessions import ForegroundSession

from .media import to_ag_ui


def interrupt(event: ApprovalRequestEvent) -> core.Interrupt:
    return core.Interrupt(
        id=event.request_id,
        reason="approval",
        message=event.action_summary,
        metadata={"detail": event.reason, "taskId": event.task_id},
        response_schema={
            "type": "object",
            "properties": {"approved": {"type": "boolean"}},
            "required": ["approved"],
        },
    )


def messages(session: ForegroundSession) -> list[dict[str, Any]]:
    result = []
    for index, entry in enumerate(session.history.load()):
        if entry["role"] not in {"user", "assistant", "tool"} or entry.get("name") == "agent_event":
            continue
        content = entry.get("content") or ""
        message = {
            "id": f"history-{index}",
            "role": entry["role"],
            "content": to_ag_ui(content) if isinstance(content, list) else content,
        }
        if calls := entry.get("tool_calls"):
            message["toolCalls"] = calls
        if call_id := entry.get("tool_call_id"):
            message["toolCallId"] = call_id
        result.append(message)
    return result


class LiveSession:
    def __init__(self, session: ForegroundSession) -> None:
        self.session = session
        self.closing = False
        self.last_outcome: Literal["failed", "cancelled"] | None = None
        self.workers: dict[str, str] = {}
        self.listeners: set[asyncio.Queue[core.BaseEvent | None]] = set()
        session.on_change = self.changed
        if session.approval_gate is not None:
            session.approval_gate.on_change = self.changed

    def changed(self, event: core.BaseEvent | None = None) -> None:
        # Enqueue only invalidations, never a backlog of potentially large attachments.
        for queue in tuple(self.listeners):
            if event is None and not queue.empty():
                continue
            if queue.full():
                # Never drop half of a subagent lifecycle. EventSource will reconnect
                # and start another subscription with a fresh snapshot.
                self.listeners.discard(queue)
                queue.shutdown(immediate=True)
            else:
                queue.put_nowait(event)

    def worker_status(self, job: JobRecord, status: str) -> None:
        if status == "running":
            self.workers[job.job_id] = job.kind
            self.changed(core.SubagentStartedEvent(subagent_run_id=job.job_id, name=job.kind))
        elif self.workers.pop(job.job_id, None) is not None:
            if status == "completed":
                self.changed(core.SubagentFinishedEvent(subagent_run_id=job.job_id))
            else:
                self.changed(core.SubagentErrorEvent(subagent_run_id=job.job_id, message=status))

    def state(self) -> core.StateSnapshotEvent:
        gate = self.session.approval_gate
        return core.StateSnapshotEvent(
            snapshot={
                "busy": self.session.turn_lock.locked(),
                "activeTurnId": self.session.active_turn_id,
                "lastOutcome": self.last_outcome,
                "interrupts": [
                    interrupt(event).model_dump(mode="json", by_alias=True, exclude_none=True)
                    for event in (gate.pending_requests() if gate is not None else [])
                ],
                "subagents": [{"id": key, "name": name} for key, name in self.workers.items()],
            }
        )

    async def subscribe(self) -> AsyncIterator[str]:
        queue: asyncio.Queue[core.BaseEvent | None] = asyncio.Queue(maxsize=64)
        self.listeners.add(queue)
        encode = EventEncoder().encode
        previous = None
        run_id = uuid4().hex
        initial_workers = list(self.workers.items())
        try:
            yield encode(core.RunStartedEvent(thread_id="main", run_id=run_id, protocol_version="1.0"))
            for key, name in initial_workers:
                yield encode(core.SubagentStartedEvent(subagent_run_id=key, name=name))
            while not self.closing:
                yield encode(self.state())
                snapshot = messages(self.session)
                if previous != snapshot:
                    yield encode(core.MessagesSnapshotEvent.model_validate({"messages": snapshot}))
                    previous = snapshot
                while True:
                    try:
                        async with asyncio.timeout(15):
                            event = await queue.get()
                    except asyncio.QueueShutDown:
                        yield encode(core.RunErrorEvent(code="slow_reader", message="Reconnect to sync session"))
                        return
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if event is not None:
                        yield encode(event)
                    break
            yield encode(
                core.RunFinishedEvent(thread_id="main", run_id=run_id, outcome=core.RunFinishedCancelledOutcome())
            )
        except (HistoryError, ValueError):
            yield encode(core.RunErrorEvent(code="invalid_history", message="Cannot load conversation"))
        finally:
            self.listeners.discard(queue)
