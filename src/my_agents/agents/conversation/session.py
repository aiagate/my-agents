import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import (
    FunctionToolResultEvent,
    ModelRequest,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.ui.ag_ui import AGUIAdapter

from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.tool import approval_tools
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.events.models import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    Event,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.scheduling import AgentScheduler

from .history import HistoryError, model_history

_LOG = logging.getLogger(__name__)

type UserContent = str | list[dict[str, Any]]
type MessageListener = Callable[[dict[str, Any]], None]


class History(Protocol):
    def load(self) -> list[dict[str, Any]]: ...
    def append(self, *new_messages: dict[str, Any]) -> list[dict[str, Any]]: ...
    def interrupt(self, pending: list[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class ConversationSnapshot:
    busy: bool
    active_turn_id: str | None
    approvals: tuple[ApprovalRequestEvent, ...]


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
        scheduler: AgentScheduler | None = None,
    ):
        self.harness, self.history = harness, history
        self.can_dispatch = worker_manager is not None
        shared = [harness.tools()]
        if worker_manager is not None:
            shared.append(worker_manager.toolset())
        if approval_gate is not None:
            shared.append(approval_tools(approval_gate))
        self.agent = Agent(llm, toolsets=shared)
        self.chat_tools = list(toolsets)
        if scheduler:
            self.chat_tools.append(scheduler.toolset())
        self.scheduler = scheduler
        self._approval_gate = approval_gate
        if approval_gate is not None:
            approval_gate.on_change = self._notify_change
        self.on_change: Callable[[], None] | None = None
        self.on_finish: Callable[[Event | None, str, str | None], None] | None = None
        self._turn_lock = asyncio.Lock()
        self._active_turn_id: str | None = None
        self._active_task: asyncio.Task | None = None

    def snapshot(self) -> ConversationSnapshot:
        pending = self._approval_gate.pending_requests() if self._approval_gate is not None else ()
        return ConversationSnapshot(self._turn_lock.locked(), self._active_turn_id, tuple(pending))

    def visible_messages(self):
        for index, entry in enumerate(self.history.load()):
            if entry["role"] in {"user", "assistant", "tool"} and entry.get("name") != "agent_event":
                yield index, entry

    def resolve_approval(self, request_id: str, approved: bool) -> bool:
        return self._approval_gate is not None and self._approval_gate.resolve(request_id, approved)

    async def stop_turn(self, turn_id: str) -> bool:
        task = self._active_task
        if task is None or self._active_turn_id != turn_id:
            return False
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return True

    def _notify_change(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:
                _LOG.exception("session observer failed")

    async def run_turn(
        self,
        user_text: UserContent,
        *,
        on_message: MessageListener | None = None,
        on_delta: Callable[[str], None] | None = None,
        event: Event | None = None,
        turn_id: str | None = None,
    ) -> str:
        """Deltas are transient. The message listener still sees each complete, persisted message."""
        user_message: dict[str, Any] = {"role": "user", "content": user_text}
        if event is not None and not isinstance(event, UserMessageEvent):
            user_message["name"] = "agent_event"
        await self._turn_lock.acquire()
        self._active_turn_id = turn_id
        self._active_task = asyncio.current_task()
        result = None
        try:
            result = await self._execute_turn(user_message, on_message, on_delta, isinstance(event, ScheduledTaskEvent))
            return result
        finally:
            self._active_task = None
            self._active_turn_id = None
            self._turn_lock.release()
            self._notify_change()
            if self.on_finish:
                try:
                    self.on_finish(event, event.event_id if event else turn_id or "", result)
                except Exception:
                    _LOG.exception("turn observer failed")

    async def _execute_turn(
        self,
        user_message: dict[str, Any],
        on_message: MessageListener | None,
        on_delta: Callable[[str], None] | None,
        scheduled: bool,
    ) -> str:
        proactive = user_message.get("name") == "agent_event"
        system_prompt = self.harness.instructions(
            foreground=True,
            proactive=proactive,
            scheduled=scheduled,
            can_dispatch=self.can_dispatch,
        )
        if self.scheduler:
            now = self.scheduler.now()
            system_prompt += f"\n\nScheduler time: {now.isoformat()} ({now.tzinfo})."

        history = self.history.load()
        prior = model_history(history)
        current = user_message["content"]
        if isinstance(current, list):
            current = model_history([user_message])[0].parts[0].content
        history = self.history.append(user_message)
        self._notify_change()
        pending: dict[str, str] = {}
        denied = False

        def record(message):
            for item in AGUIAdapter.dump_messages([message]):
                # AG-UI stores the original thinking field and provider in encrypted_value.
                exclude = {"id"} if item.role == "reasoning" else {"id", "encrypted_value"}
                entry = item.model_dump(mode="json", exclude_none=True, exclude=exclude)
                self.history.append(entry)
                history.append(entry)
                self._notify_change()
                if on_message and item.role != "reasoning":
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
            refreshed[-1].instructions = messages[-1].instructions
            return refreshed

        async def response_received(ctx, *, request_context, response):
            if denied and response.tool_calls:
                raise PermissionError("tool calls after approval denial")
            if len({call.tool_call_id for call in response.tool_calls}) != len(response.tool_calls):
                raise ValueError("duplicate tool call ID")
            for call in response.tool_calls:
                pending[call.tool_call_id] = call.tool_name
            record(response)
            return response

        async def guarded_call(ctx, *, call, tool_def, args, handler):
            if denied or ("request_approval" in pending.values() and call.tool_name != "request_approval"):
                return "Skipped: approval not granted"
            return await handler(args)

        async def stream(ctx, events):
            nonlocal denied
            async for event in events:
                match event:
                    case PartStartEvent(part=TextPart(content=text)) if on_delta and text:
                        on_delta(text)
                    case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if on_delta and text:
                        on_delta(text)
                    case FunctionToolResultEvent(part=part):
                        if pending.pop(part.tool_call_id, None) == "request_approval":
                            denied |= part.content != {"approved": True}
                        record(ModelRequest(parts=[part]))

        hooks = Hooks(
            process_history=refresh,
            after_model_request=response_received,
            tool_execute=guarded_call,
            prepare_tools=lambda ctx, tools: [] if denied else tools,
        )
        try:
            with Agent.parallel_tool_call_execution_mode("sequential"):
                result = await self.agent.run(
                    current,
                    run_id=self._active_turn_id,
                    usage_limits=UsageLimits(request_limit=None),
                    message_history=prior,
                    instructions=system_prompt,
                    toolsets=[] if proactive else [*self.chat_tools, *self.harness.web_tools()],
                    capabilities=[hooks],
                    event_stream_handler=stream,
                )
            return result.output
        finally:
            if pending:
                self.history.interrupt(list(pending))

    async def handle_event(self, event: Event) -> str | None:
        match event:
            case ApprovalResponseEvent():
                self.resolve_approval(event.request_id, event.approved)
                return None
            case UserMessageEvent():
                return await self.run_turn(event.text, event=event)
            case ScheduledTaskEvent():
                text = event.prompt
            case HeartbeatEvent():
                changes = event.model_dump(exclude={"event_id", "created_at"}, exclude_defaults=True)
                text = json.dumps({"event_type": event.event_type, **changes}, ensure_ascii=False)
            case WorkerCompletedEvent() | McpNotificationEvent():
                text = event.model_dump_json(exclude={"event_id", "created_at"})
            case _:
                return None
        return await self.run_turn(text, event=event)
