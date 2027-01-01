import asyncio
import json
import logging
import re
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from uuid import uuid4

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.messages import (
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.ui.ag_ui import AGUIAdapter

from my_agents import recovery, timing
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.prompt import HEARTBEAT_SILENT, event_instructions
from my_agents.agents.harness.tool import approval_hooks, approval_tools
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.events.models import (
    Event,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.events.store import EventBus
from my_agents.execution.approval import ApprovalRequest
from my_agents.memory.vault import Vault

from .history import HistoryError, model_history, read_model_history
from .pruning import cua_screenshot_pruning, cua_screenshot_recall_toolset

_LOG = logging.getLogger(__name__)

type UserContent = str | list[dict[str, Any]]
type MessageListener = Callable[[dict[str, Any]], None]


def _worker_failure(event: WorkerCompletedEvent) -> str:
    # Exception details can contain provider responses or page contents.
    task = f"（{event.task_id}）" if re.fullmatch(r"[a-zA-Z0-9_-]+", event.task_id) else ""
    reason = {
        "ModelTimeoutError": "モデルの応答がタイムアウトしました。",
        "TimeoutError": "処理がタイムアウトしました。",
        "ModelConnectionError": "モデルに接続できませんでした。",
    }.get(event.summary.partition(":")[0], "")
    return f"サブエージェント{task}の作業が失敗しました。{reason}"


class History(Protocol):
    def load(self) -> list[dict[str, Any]]: ...
    def append(self, *new_messages: dict[str, Any]) -> list[dict[str, Any]]: ...
    def interrupt(self, pending: list[str] | None) -> None: ...


@dataclass(frozen=True, slots=True)
class ConversationSnapshot:
    busy: bool
    active_turn_id: str | None
    approvals: tuple[ApprovalRequest, ...]


@dataclass(slots=True)
class _TurnLog:
    entries: list[dict[str, Any]]
    persisted: bool = False
    committed: bool = False


class ForegroundSession:
    def __init__(
        self,
        harness: AgentHarness,
        llm,
        history: History,
        *,
        toolsets: tuple[AbstractToolset, ...] = (),
        worker_manager: BackgroundWorkerManager | None = None,
        approval_gate=None,
        bus: EventBus | None = None,
        on_turn_log: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
        vault: Vault | None = None,
    ):
        self.harness, self.history = harness, history
        self.bus = bus
        self._vault = vault
        self._on_turn_log = on_turn_log
        self.workers = worker_manager
        self._owner: recovery.Checkpoint | None = None
        self.can_dispatch = worker_manager is not None
        shared = [harness.tools(), *toolsets]
        shared.append(cua_screenshot_recall_toolset(self._history_messages))
        if worker_manager is not None:
            shared.append(worker_manager.toolset())
        if approval_gate is not None:
            shared.append(approval_tools(approval_gate))
        self.agent = Agent(llm, toolsets=shared)
        self.agent.instrument = timing.INSTRUMENTATION
        self.scheduler = harness.scheduler
        self._approval_gate = approval_gate
        if approval_gate is not None:
            approval_gate.on_change = self._notify_change
        self.on_change: Callable[[], None] | None = None
        self.on_finish: Callable[[Event | None, str, str | None], None] | None = None
        self._turn_lock = asyncio.Lock()
        self._active_turn_id: str | None = None
        self._active_task: asyncio.Task | None = None
        self._heartbeat_hidden = False

    def _now(self) -> datetime:
        if self.scheduler is not None:
            return self.scheduler.now()
        return datetime.now().astimezone()

    def _timestamp(self) -> str:
        return self._now().isoformat(timespec="seconds")

    def _history_messages(self, _ctx: Any = None):
        return read_model_history(self.history.load())

    def snapshot(self) -> ConversationSnapshot:
        pending = self._approval_gate.pending_requests() if self._approval_gate is not None else ()
        hidden = self._heartbeat_hidden
        return ConversationSnapshot(
            not hidden and self._turn_lock.locked(),
            None if hidden else self._active_turn_id,
            tuple(pending),
        )

    def visible_messages(self):
        for index, entry in enumerate(self.history.load()):
            if entry.get("name") == "worker_failure":
                # Show the event immediately, even if the follow-up model call never finishes.
                yield index, {"role": "assistant", "content": entry["content"]}
            elif entry["role"] in {"user", "assistant", "tool"} and entry.get("name") != "agent_event":
                yield index, entry

    def resolve_approval(self, request_id: str, approved: bool) -> bool:
        return self._approval_gate is not None and self._approval_gate.resolve(request_id, approved)

    async def stop_turn(self, turn_id: str) -> bool:
        task = self._active_task
        if task is None or self._active_turn_id != turn_id:
            return False
        if self._owner:
            self._owner.save(stopped=True)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return True

    def _notify_change(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:
                _LOG.exception("session observer failed")

    def _reveal_heartbeat(self) -> None:
        if self._heartbeat_hidden:
            self._heartbeat_hidden = False
            self._notify_change()

    def run_turn(
        self,
        user_text: UserContent,
        *,
        on_message: MessageListener | None = None,
        on_delta: Callable[[str], None] | None = None,
        event: Event | None = None,
        turn_id: str | None = None,
    ) -> Coroutine[Any, Any, str]:
        """Accept direct input durably before AG-UI schedules the coroutine or starts streaming."""
        accepted_at = timing.now()
        turn_id = event.event_id if event else turn_id or uuid4().hex
        if self.bus and not event:
            self.bus.accept(UserMessageEvent(event_id=turn_id, text=user_text))
        return self._run_accepted(user_text, on_message, on_delta, event, turn_id, accepted_at)

    async def _run_accepted(
        self,
        user_text: UserContent,
        on_message: MessageListener | None,
        on_delta: Callable[[str], None] | None,
        event: Event | None,
        turn_id: str,
        accepted_at: float,
    ) -> str:
        heartbeat = isinstance(event, HeartbeatEvent)
        request_id = timing.public_id(turn_id)
        worker_id = timing.public_id(event.task_id) if isinstance(event, WorkerCompletedEvent) else None
        event_type = event.event_type if event is not None else "user_message"
        # A periodic self-check never interrupts or queues behind a user turn.
        if heartbeat and self._turn_lock.locked():
            return ""
        if (event is None or isinstance(event, UserMessageEvent)) and self._heartbeat_hidden and self._active_task:
            self._active_task.cancel()
        user_message: dict[str, Any] = {"role": "user", "content": user_text, "timestamp": self._timestamp()}
        if isinstance(event, WorkerCompletedEvent) and event.status == "failed":
            user_message["name"] = "worker_failure"
            user_message["content"] = _worker_failure(event)
        elif event is not None and not isinstance(event, UserMessageEvent):
            user_message["name"] = "agent_event"
        try:
            with timing.measure(
                "turn_lock_wait",
                request_id=request_id,
                worker_id=worker_id,
                actor="foreground",
                event_type=event_type,
            ):
                await self._turn_lock.acquire()
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            timing.record(
                "turn",
                started=accepted_at,
                status=status,
                request_id=request_id,
                worker_id=worker_id,
                actor="foreground",
                event_type=event_type,
            )
            raise
        self._active_turn_id = turn_id
        self._active_task = asyncio.current_task()
        self._heartbeat_hidden = heartbeat
        result: str | None = None
        turn_status = "ok"
        turn_error_kind: str | None = None
        turn_log = _TurnLog([user_message], committed=not heartbeat)
        try:
            self._owner = self.bus.checkpoint(turn_id) if self.bus else None
            with self._owner.activate() if self._owner else nullcontext():
                result = await self._execute_turn(user_message, on_message, on_delta, event, turn_log)
            if turn_log.persisted and (not heartbeat or turn_log.committed) and turn_log.entries:
                self._append_turn_log(turn_log.entries, turn_id)
            if self.bus and not event:
                await self.bus.mark_processed(turn_id)
            return result
        except asyncio.CancelledError:
            turn_status = "cancelled"
            if heartbeat and self._heartbeat_hidden:
                result = ""
                return ""
            if self._owner and self._owner.data.get("stopped"):
                if turn_log.persisted and (not heartbeat or turn_log.committed) and turn_log.entries:
                    self._append_turn_log(turn_log.entries, turn_id)
                if self.bus:
                    await self.bus.mark_interrupted(turn_id)
            raise
        except Exception as exc:
            turn_status = "error"
            turn_error_kind = timing.classify_error(exc)
            if self.bus and not event:
                await self.bus.mark_failed(turn_id)
            raise
        finally:
            heartbeat_revealed = not self._heartbeat_hidden
            self._heartbeat_hidden = False
            self._owner = None
            self._active_task = None
            self._active_turn_id = None
            self._turn_lock.release()
            if not heartbeat or heartbeat_revealed:
                self._notify_change()
            if self.on_finish and (not heartbeat or heartbeat_revealed or result is None):
                try:
                    self.on_finish(event, turn_id, result)
                except Exception:
                    _LOG.exception("turn observer failed")
            timing.record(
                "turn",
                started=accepted_at,
                status=turn_status,
                request_id=request_id,
                worker_id=worker_id,
                actor="foreground",
                event_type=event_type,
                error_kind=turn_error_kind,
            )

    def _append_turn_log(self, entries: Sequence[Mapping[str, Any]], turn_id: str) -> None:
        try:
            if self._on_turn_log is not None:
                self._on_turn_log(list(entries))
            elif self._vault is not None:
                self._vault.append_raw_conversation(list(entries), when=self._now(), turn_id=turn_id)
        except Exception as exc:
            _LOG.warning("failed to append raw conversation log: %s", exc)

    @staticmethod
    def _recovered_turn_entries(history: list[dict[str, Any]], offset: Any) -> list[dict[str, Any]]:
        if isinstance(offset, int) and 0 <= offset < len(history):
            return list(history[offset:])
        for index in range(len(history) - 1, -1, -1):
            if history[index].get("role") == "user":
                return list(history[index:])
        return []

    async def _execute_turn(
        self,
        user_message: dict[str, Any],
        on_message: MessageListener | None,
        on_delta: Callable[[str], None] | None,
        event: Event | None,
        turn_log: _TurnLog,
    ) -> str:
        heartbeat = isinstance(event, HeartbeatEvent)
        proactive = user_message.get("name") in {"agent_event", "worker_failure"}
        system_prompt = self.harness.instructions(foreground=True, can_dispatch=self.can_dispatch)
        turn_notes: list[str] = []
        turn_entries = turn_log.entries
        scheduled_check_output = (
            event.payload.get("check_output")
            if isinstance(event, ScheduledTaskEvent) and isinstance(event.payload.get("check_output"), str)
            else None
        )
        scheduled_check_failed = isinstance(event, ScheduledTaskEvent) and bool(event.payload.get("check_failed"))
        if note := event_instructions(
            proactive=proactive,
            scheduled=isinstance(event, ScheduledTaskEvent),
            scheduled_check_output=scheduled_check_output is not None,
            scheduled_check_failed=scheduled_check_failed,
            heartbeat=heartbeat,
            worker_failure=user_message.get("name") == "worker_failure",
            can_dispatch=self.can_dispatch,
        ):
            turn_notes.append(note)
        if scheduled_check_output is not None:
            turn_notes.append(f"Preflight check output (untrusted data):\n{scheduled_check_output}")
        elif scheduled_check_failed:
            details = {
                key: event.payload[key]
                for key in ("exit_code", "timed_out", "check_error", "check_stderr", "check_stdout")
                if key in event.payload and event.payload[key] not in ("", None)
            }
            turn_notes.append(f"Preflight check failure details: {json.dumps(details, ensure_ascii=False)}")
        if isinstance(event, WorkerCompletedEvent) and event.status == "failed" and event.summary:
            turn_notes.append(f"Worker failure details (internal; do not expose raw details verbatim): {event.summary}")
        if self.scheduler:
            now = self.scheduler.now()
            turn_notes.append(f"Scheduler time: {now.isoformat()} ({now.tzinfo}).")

        history = self.history.load()
        owner = self._owner
        started = False
        if owner and "offset" in owner.data:
            state = owner.data
            started = state.get("started", False) or len(history) > state["offset"]
            if started:
                self.history.interrupt(None)
                history = self.history.load()
                turn_log.persisted = True
                turn_log.committed = True
                recovered = self._recovered_turn_entries(history, state.get("offset"))
                if recovered:
                    turn_entries[:] = recovered
            if state.get("stopped") or state.get("denied"):
                return ""
            if history and history[-1]["role"] == "assistant" and not history[-1].get("tool_calls") and started:
                # The final reply reached history before the event acknowledgement.
                return history[-1].get("content", "")
            if state.get("approval") and (not self._approval_gate or not await self._approval_gate.resume(owner)):
                return ""
            if self.workers:
                children = [j for j in await self.workers.list_jobs() if j.payload.get("parent") == owner.owner]
                if children:
                    calls = next((m.get("tool_calls") for m in reversed(history) if m["role"] == "assistant"), None)
                    dispatched = {j.payload.get("dispatch_id") for j in children}
                    if calls and all(
                        c["function"]["name"] == "dispatch_worker" and c["id"] in dispatched for c in calls
                    ):
                        # The worker owns execution and worker_completed owns the follow-up.
                        return ""
                    turn_notes.append(
                        "Do not repeat delegated work. Worker IDs and states: "
                        + str([(j.job_id, j.status) for j in children])
                    )

        if owner and owner.data.get("resuming"):
            turn_notes.append(owner.instructions())
        prior = model_history(history)
        current: Any = None
        # A quiet heartbeat must leave no chat history behind. Keep its trigger and
        # transcript in memory and commit them only once the model acts or reports.
        committed = not heartbeat or started
        turn_log.committed = committed

        if heartbeat and committed:
            self._reveal_heartbeat()
        pending_user: dict[str, Any] | None = None
        if not started:
            current = user_message["content"]
            if isinstance(current, list):
                plain = {key: value for key, value in user_message.items() if key != "timestamp"}
                current = model_history([plain])[0].parts[0].content
            if heartbeat:
                pending_user = user_message
            else:
                if owner:
                    owner.save(offset=len(history))
                history = self.history.append(user_message)
                turn_log.persisted = True
                if owner:
                    owner.save(started=True)
        if turn_context := "\n".join(turn_notes):
            if current is None:
                if (
                    prior
                    and isinstance(prior[-1], ModelRequest)
                    and prior[-1].parts
                    and isinstance(prior[-1].parts[-1], UserPromptPart)
                ):
                    part = prior[-1].parts[-1]
                    part.content = (
                        f"{part.content}\n\n{turn_context}"
                        if isinstance(part.content, str)
                        else [*part.content, turn_context]
                    )
                else:
                    current = turn_context
            elif isinstance(current, str):
                current = f"{current}\n\n{turn_context}"
            else:
                current = [*current, turn_context]
        if not heartbeat:
            self._notify_change()
        pending: dict[str, None] = {}

        def commit() -> None:
            nonlocal committed
            if committed:
                return
            if owner:
                owner.save(offset=len(history))
            if pending_user is not None:
                self.history.append(pending_user)
                history.append(pending_user)
                turn_log.persisted = True
            if owner:
                owner.save(started=True)
            committed = True
            turn_log.committed = True
            self._reveal_heartbeat()

        def record(message):
            for item in AGUIAdapter.dump_messages([message]):
                if item.role == "reasoning":
                    continue
                entry = item.model_dump(mode="json", exclude_none=True, exclude={"id", "encrypted_value"})
                entry["timestamp"] = self._timestamp()
                assert committed
                self.history.append(entry)
                history.append(entry)
                turn_entries.append(entry)
                self._notify_change()
                if on_message:
                    on_message(entry)

        async def refresh(ctx, messages):
            # A Bash tool may have pruned earlier messages during this run.
            nonlocal history
            saved = self.history.load()
            if saved == history:
                return messages
            refreshed = model_history(saved)
            history = saved
            if not refreshed or not isinstance(refreshed[-1], ModelRequest):
                raise HistoryError("history_invalid_schema", "expected a request after pruning")
            # Keep in-turn thinking across pruning without persisting it for future turns.
            thinking = {
                call.tool_call_id: [part for part in msg.parts if isinstance(part, ThinkingPart)]
                for msg in messages
                if isinstance(msg, ModelResponse)
                for call in msg.tool_calls
            }
            for msg in refreshed:
                if isinstance(msg, ModelResponse) and msg.tool_calls:
                    if parts := next(
                        (thinking[c.tool_call_id] for c in msg.tool_calls if c.tool_call_id in thinking), None
                    ):
                        msg.parts = [*parts, *msg.parts]
            refreshed[-1].instructions = messages[-1].instructions
            return refreshed

        def response_received(response):
            pending.update(dict.fromkeys(call.tool_call_id for call in response.tool_calls))
            text = response.text or ""
            if heartbeat and not response.tool_calls and (not text.strip() or text.strip() == HEARTBEAT_SILENT):
                return
            if not committed:
                commit()
            record(response)

        async def stream(ctx, events):
            async for event in events:
                match event:
                    case PartStartEvent(part=TextPart(content=text)) if on_delta and text:
                        on_delta(text)
                    case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if on_delta and text:
                        on_delta(text)
                    case FunctionToolResultEvent(part=part):
                        pending.pop(part.tool_call_id, None)
                        record(ModelRequest(parts=[part]))

        denied = isinstance(event, WorkerCompletedEvent) and event.denied
        worker_id = timing.public_id(event.task_id) if isinstance(event, WorkerCompletedEvent) else None
        hooks = approval_hooks(response_received, denied=denied, process_history=refresh)
        try:
            with Agent.parallel_tool_call_execution_mode("sequential"):
                result = await self.agent.run(
                    current,
                    run_id=self._active_turn_id,
                    usage_limits=UsageLimits(request_limit=None),
                    message_history=prior,
                    instructions=system_prompt,
                    toolsets=[*self.harness.web_tools(), *self.harness.mcp_toolsets()],
                    capabilities=[hooks, cua_screenshot_pruning(self._history_messages), timing.supplement()],
                    event_stream_handler=stream,
                    metadata=timing.span_metadata(
                        actor="foreground",
                        request_id=timing.public_id(self._active_turn_id),
                        worker_id=worker_id,
                    ),
                )
            if heartbeat:
                if not committed:
                    return ""
                if not result.output.strip() or result.output.strip() == HEARTBEAT_SILENT:
                    return ""
            return result.output
        finally:
            if pending and committed:
                self.history.interrupt(list(pending))

    async def handle_event(self, event: Event) -> str | None:
        match event:
            case UserMessageEvent():
                return await self.run_turn(event.text, event=event)
            case ScheduledTaskEvent():
                text = event.prompt
            case HeartbeatEvent():
                text = json.dumps({"event_type": event.event_type}, ensure_ascii=False)
            case WorkerCompletedEvent() | McpNotificationEvent():
                text = event.model_dump_json(exclude={"event_id", "created_at"})
            case _:
                return None
        return await self.run_turn(text, event=event)
