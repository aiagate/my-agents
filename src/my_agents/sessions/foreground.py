import asyncio
import inspect
import json
from dataclasses import asdict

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
from my_agents.harness import ToolRegistry, bash_tool_spec, build_system_prompt, parse_bash_arguments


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
    ):
        self.settings, self.bus, self.llm = settings, bus, llm
        self.vault, self.history = vault, history
        self.tool_registry = _bash_registry(bash_sandbox) if tool_registry is None else tool_registry
        if worker_manager is not None:
            worker_manager.register_tools(self.tool_registry)
        self.approval_gate, self.meter, self.on_response = approval_gate, meter, on_response
        self._lock = asyncio.Lock()
        self._consumer = None
        self._handlers = set()

    async def run_turn(self, user_text: str) -> str:
        async with self._lock:
            prompt = build_system_prompt(
                self.settings.workspace_path, self.settings.obsidian_vault_path, self.vault.read_memory_index()
            )
            messages = [
                {"role": "system", "content": prompt},
                *self.history.load(),
                {"role": "user", "content": user_text},
            ]
            text = await _chat(self.llm, messages, self.tool_registry, self.meter)
            self.history.save(messages[1:])
            if self.on_response is not None:
                pending = self.on_response(text)
                if inspect.isawaitable(pending):
                    await pending
            return text

    async def handle_event(self, event: Event) -> str | None:
        match event:
            case ApprovalResponseEvent():
                if self.approval_gate is not None:
                    self.approval_gate.resolve(event.request_id, event.approved)
                return None
            case UserMessageEvent() | VoiceUtteranceEvent():
                text = event.text
            case ScheduledTaskEvent():
                text = event.prompt
            case WorkerCompletedEvent() | McpNotificationEvent() | HeartbeatEvent():
                text = event.model_dump_json(exclude={"event_id", "created_at"})
            case _:
                return None
        return await self.run_turn(text)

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
