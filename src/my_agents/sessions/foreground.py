import asyncio
import inspect
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from my_agents.bus import (
    ApprovalResponseEvent,
    Event,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    VoiceUtteranceEvent,
    WorkerCompletedEvent,
)
from my_agents.harness import (
    HistoryError,
    ToolRegistry,
    bash_tool_spec,
    build_system_prompt,
    parse_bash_arguments,
    validate_chat_history,
)
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.llm import ToolCall
from my_agents.sandbox import CuaAction

_LOG = logging.getLogger(__name__)

type UserContent = str | list[dict[str, Any]]
type MessageListener = Callable[[dict[str, Any]], None]


def _register_approval(registry, gate):
    async def request(args):
        action, detail = args.get("action"), args.get("detail", "")
        if not isinstance(action, str) or not action.strip() or not isinstance(detail, str):
            raise ValueError("approval requires a non-empty action and optional text detail")
        approved = await gate.request(CuaAction("foreground", action, {"reason": detail}))
        return {"approved": approved}

    registry.register(
        "request_approval",
        "Ask the user to approve an action before executing it.",
        {
            "type": "object",
            "properties": {"action": {"type": "string"}, "detail": {"type": "string"}},
            "required": ["action"],
        },
        request,
    )


def _bash_registry(sandbox):
    registry = ToolRegistry()

    async def execute(args):
        result = await sandbox.execute(*parse_bash_arguments(args))
        return json.dumps(asdict(result), ensure_ascii=False)

    registry.register(**bash_tool_spec()["function"], handler=execute)
    return registry


async def _chat(llm, messages, registry, meter=None):
    while True:
        reply = await llm.chat(messages, tools=registry.get_tool_specs())
        if meter is not None:
            meter.record_usage(reply.prompt_tokens, reply.completion_tokens, reply.total_tokens)
        message = {"role": "assistant", "content": reply.content}
        messages.append(message)
        if not reply.tool_calls:
            return reply.content
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
            for c in reply.tool_calls
        ]
        for call in reply.tool_calls:
            try:
                value = await registry.execute(call.name, call.arguments)
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})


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
        tool_registry=None,
        worker_manager=None,
        approval_gate=None,
        meter=None,
        on_response=None,
        on_error=None,
    ):
        self.settings, self.bus, self.llm = settings, bus, llm
        self.bash_sandbox = bash_sandbox
        self.vault, self.history = vault, history
        self.tool_registry = _bash_registry(bash_sandbox) if tool_registry is None else tool_registry
        if worker_manager is not None:
            worker_manager.register_tools(self.tool_registry)
        if approval_gate is not None:
            _register_approval(self.tool_registry, approval_gate)
        self.approval_gate, self.meter, self.on_response = approval_gate, meter, on_response
        self.on_error = on_error
        self.on_change: Callable[[], None] | None = None
        self._lock = asyncio.Lock()
        self._consumer = None
        self._handlers = set()
        # Text and voice turns share one history.json; serialize both paths.
        self._turn_lock = asyncio.Lock()
        self._turn_task: asyncio.Task[str] | None = None

    @property
    def turn_lock(self) -> asyncio.Lock:
        """The lock a voice turn holds for its load -> LLM -> save cycle."""
        return self._turn_lock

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
    ) -> str:
        """Deltas are transient. The message listener still sees each complete, persisted message."""
        user_message: dict[str, Any] = {"role": "user", "content": user_text}
        if synthetic:
            user_message["name"] = "agent_event"
        await self._turn_lock.acquire()
        try:
            # Track only the executing turn: a queued turn is not in progress.
            task = asyncio.create_task(self._execute_turn(user_message, on_message, on_delta))
            self._turn_task = task
            return await task
        finally:
            self._turn_task = None
            self._turn_lock.release()
            self._notify_change()

    def interrupt_turn(self) -> None:
        """Barge-in: stop the in-flight turn; the next one still runs."""
        task = self._turn_task
        # A second cancel would abort the cleanup running in the finally.
        if task is not None and not task.done() and not task.cancelling():
            task.cancel()

    async def _notify_error(self, code: str, message: str) -> None:
        if self.on_error is None:
            return
        pending = self.on_error(code, message)
        if inspect.isawaitable(pending):
            await pending

    async def _history_messages(self, *, report_errors: bool = True) -> list[dict[str, Any]]:
        """Read history; corruption is reported, never repaired behind the user."""
        try:
            history = self.history.load()
            validate_chat_history(history)
        except HistoryError as exc:
            if report_errors:
                await self._notify_error(exc.code, str(exc))
            raise
        return history

    async def _append_history(self, *messages: dict[str, Any]) -> None:
        try:
            self.history.append(*messages)
            self._notify_change()
        except HistoryError as exc:
            await self._notify_error(exc.code, str(exc))
            raise

    async def _execute_turn(
        self,
        user_message: dict[str, Any],
        on_message: MessageListener | None,
        on_delta: Callable[[str], None] | None,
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
            can_dispatch=self.tool_registry.has("dispatch_worker"),
            extra_instructions=(
                "Call request_approval before destructive, external or confirmation-required actions. "
                "Wait for approval before proceeding."
                if self.approval_gate is not None
                else ""
            ),
        )
        await self._history_messages()
        await self._append_history(user_message)

        denied = False
        while True:
            # Reload before every request so the model's own pruning is sent.
            history = await self._history_messages()
            messages = [{"role": "system", "content": system_prompt}, *history]
            tools = None if denied else self.tool_registry.get_tool_specs()
            if on_delta is not None and "on_delta" in inspect.signature(self.llm.chat).parameters:
                reply = await self.llm.chat(messages, tools=tools, on_delta=on_delta)
            else:
                reply = await self.llm.chat(messages, tools=tools)
            if self.meter is not None:
                self.meter.record_usage(reply.prompt_tokens, reply.completion_tokens, reply.total_tokens)

            if denied and reply.tool_calls:
                raise PermissionError("tool calls after approval denial")

            assistant_message: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if reply.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                    }
                    for call in reply.tool_calls
                ]
            await self._append_history(assistant_message)

            if not reply.tool_calls:
                if on_message is not None:
                    on_message(assistant_message)
                if self.on_response is not None:
                    pending = self.on_response(reply.content)
                    if inspect.isawaitable(pending):
                        await pending
                return reply.content

            denied = await self._run_tool_group(assistant_message, reply.tool_calls, on_message)

    async def _run_tool_group(
        self, message: dict[str, Any], calls: Sequence[ToolCall], on_message: MessageListener | None
    ) -> bool:
        """Return whether approval was denied, including malformed or failed requests."""
        written: set[str] = set()
        denied = False
        # Never execute actions ahead of an approval in the same batch.
        pending = sum(call.name == "request_approval" for call in calls)
        try:
            if on_message is not None:
                on_message(message)
            for call in calls:
                approval = call.name == "request_approval"
                if denied or (pending and not approval):
                    text = "Skipped: approval not granted"
                else:
                    try:
                        value = await self.tool_registry.execute(call.name, call.arguments)
                        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                        if approval:
                            pending -= 1
                            denied = value != {"approved": True}
                    except Exception as exc:
                        denied = approval
                        text = f"{type(exc).__name__}: {exc}"
                result = {"role": "tool", "tool_call_id": call.id, "content": text}
                await self._append_history(result)
                written.add(call.id)
                if on_message is not None:
                    on_message(result)
        except (asyncio.CancelledError, Exception):
            # Keep history sendable on barge-in or a failed output listener.
            self._complete_interrupted_tool_calls(calls, written)
            raise
        return denied

    def _complete_interrupted_tool_calls(self, calls: Sequence[ToolCall], written: set[str]) -> None:
        """Answer only the calls of the group this turn was running.

        The group is matched to the assistant message by ids and order, so an
        external edit is left alone. Nothing is restored from the backup: a
        broken history keeps its bytes and fails the next turn, and results
        already recorded stay put.
        """
        try:
            messages = self.history.load()
        except HistoryError:
            return
        group = len(messages) - 1
        while group >= 0 and messages[group].get("role") == "tool":
            group -= 1
        if group < 0 or messages[group].get("role") != "assistant":
            return
        stored = messages[group].get("tool_calls")
        ids = [call.id for call in calls]
        if (
            not isinstance(stored, list)
            or [call.get("id") if isinstance(call, dict) else None for call in stored] != ids
        ):
            return
        answered = [message.get("tool_call_id") for message in messages[group + 1 :]]
        if answered != ids[: len(answered)]:
            return
        missing = ids[len(answered) :]
        # A finished result vanished from the file: that edit is the user's to
        # fix, not something to paper over with an invented result.
        if not missing or any(call_id in written for call_id in missing):
            return
        completed = [
            *messages,
            *(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "interrupted: the turn was cancelled before this tool finished",
                }
                for call_id in missing
            ),
        ]
        # Only a history that is whole again is worth keeping.
        try:
            validate_chat_history(completed)
        except HistoryError:
            return
        try:
            self.history.save(completed)
        except HistoryError:
            return

    async def handle_event(self, event: Event) -> str | None:
        match event:
            case ApprovalResponseEvent():
                if self.approval_gate is not None:
                    self.approval_gate.resolve(event.request_id, event.approved)
                return None
            case UserMessageEvent() | VoiceUtteranceEvent():
                return await self.run_turn(event.text)
            case ScheduledTaskEvent():
                text = event.prompt
            case WorkerCompletedEvent() | McpNotificationEvent() | HeartbeatEvent():
                text = event.model_dump_json(exclude={"event_id", "created_at"})
            case _:
                return None
        return await self.run_turn(text, synthetic=True)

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
