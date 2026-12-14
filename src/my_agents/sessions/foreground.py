import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

from pydantic_ai import Agent, FunctionToolset, RunContext, UsageLimits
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

from my_agents.bus import (
    ApprovalResponseEvent,
    Event,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.harness import (
    HistoryError,
    build_system_prompt,
    model_history,
)
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.harness.tool import NonEmpty, execution_tools
from my_agents.sandbox import CuaAction

from .scheduler import AgentScheduler

_LOG = logging.getLogger(__name__)

type UserContent = str | list[dict[str, Any]]
type MessageListener = Callable[[dict[str, Any]], None]


def _approval_tools(gate) -> FunctionToolset:
    tools = FunctionToolset(
        instructions=(
            "Call request_approval before destructive, external or confirmation-required actions. "
            "Wait for approval before proceeding."
        )
    )

    @tools.tool
    async def request_approval(ctx: RunContext, action: NonEmpty, detail: str = "") -> dict:
        """Ask the user to approve an action before executing it."""
        approved = await gate.request(CuaAction(ctx.run_id or "foreground", action, {"reason": detail}))
        return {"approved": approved}

    return tools


class ForegroundSession:
    def __init__(
        self,
        settings,
        bus,
        llm,
        bash_sandbox,
        vault,
        history,
        *,
        toolsets: tuple[AbstractToolset, ...] = (),
        worker_manager=None,
        approval_gate=None,
        scheduler: AgentScheduler | None = None,
    ):
        self.settings, self.bus = settings, bus
        self.bash_sandbox = bash_sandbox
        self.vault, self.history = vault, history
        self.can_dispatch = worker_manager is not None
        shared = [execution_tools(bash_sandbox, worker_manager.cua_runner if worker_manager else None)]
        if worker_manager is not None:
            shared.append(worker_manager.toolset())
        if approval_gate is not None:
            shared.append(_approval_tools(approval_gate))
        self.agent = Agent(llm, toolsets=shared)
        self.chat_tools = list(toolsets)
        if scheduler:
            self.chat_tools.append(scheduler.toolset())
        self.scheduler = scheduler
        self.approval_gate = approval_gate
        self.on_change: Callable[[], None] | None = None
        self._consumer = None
        self._handlers = set()
        self.turn_lock = asyncio.Lock()
        self.active_turn_id: str | None = None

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
        synthetic: bool = False,
        scheduled: bool = False,
        turn_id: str | None = None,
    ) -> str:
        """Deltas are transient. The message listener still sees each complete, persisted message."""
        user_message: dict[str, Any] = {"role": "user", "content": user_text}
        if synthetic:
            user_message["name"] = "agent_event"
        await self.turn_lock.acquire()
        self.active_turn_id = turn_id
        try:
            return await self._execute_turn(user_message, on_message, on_delta, scheduled)
        finally:
            self.active_turn_id = None
            self.turn_lock.release()
            self._notify_change()

    async def _execute_turn(
        self,
        user_message: dict[str, Any],
        on_message: MessageListener | None,
        on_delta: Callable[[str], None] | None,
        scheduled: bool,
    ) -> str:
        # Re-read every turn so model or batch edits reach this live session.
        # The live sandbox decides which paths the model sees, not settings alone.
        workspace_path, vault_path = resolve_agent_paths(self.bash_sandbox, self.settings)
        proactive = user_message.get("name") == "agent_event"
        system_prompt = build_system_prompt(
            workspace_path,
            vault_path,
            notes=self.vault.read_prompt_notes(foreground=True, proactive=proactive),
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
                entry = item.model_dump(mode="json", exclude_none=True, exclude={"id", "encrypted_value"})
                self.history.append(entry)
                history.append(entry)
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
                    run_id=self.active_turn_id,
                    usage_limits=UsageLimits(request_limit=None),
                    message_history=prior,
                    instructions=system_prompt,
                    toolsets=[] if proactive else self.chat_tools,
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
                if self.approval_gate is not None:
                    self.approval_gate.resolve(event.request_id, event.approved)
                return None
            case UserMessageEvent():
                return await self.run_turn(event.text)
            case ScheduledTaskEvent():
                text = event.prompt
            case HeartbeatEvent():
                changes = event.model_dump(exclude={"event_id", "created_at"}, exclude_defaults=True)
                text = json.dumps({"event_type": event.event_type, **changes}, ensure_ascii=False)
            case WorkerCompletedEvent() | McpNotificationEvent():
                text = event.model_dump_json(exclude={"event_id", "created_at"})
            case _:
                return None
        return await self.run_turn(text, synthetic=True, scheduled=isinstance(event, ScheduledTaskEvent))

    async def _process(self, event):
        try:
            await self.bus.mark_in_progress(event.event_id)
            await self.handle_event(event)
        except asyncio.CancelledError:
            await self.bus.mark_interrupted(event.event_id)
            raise
        except Exception:
            await self.bus.mark_failed(event.event_id)
        else:
            await self.bus.mark_processed(event.event_id)

    async def _consume(self):
        while True:
            event = await self.bus.next_event()
            task = asyncio.Task(self._process(event), loop=asyncio.get_running_loop(), eager_start=True)
            self._handlers.add(task)
            task.add_done_callback(self._handlers.discard)

    async def start(self) -> None:
        if self._consumer is None:
            self._consumer = asyncio.create_task(self._consume())

    async def stop(self) -> None:
        if self._consumer is not None:
            tasks = [self._consumer, *self._handlers]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._consumer = None
