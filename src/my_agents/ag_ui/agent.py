"""Translate AG-UI HTTP/SSE runs into turns on the single foreground session."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from ag_ui import core
from ag_ui.encoder import EventEncoder
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from my_agents.bus import ApprovalRequestEvent
from my_agents.harness import HistoryError
from my_agents.sessions import ForegroundSession

from .live import LiveSession, interrupt, messages
from .media import to_openai

type Content = str | list[dict[str, Any]]
type Output = asyncio.Queue[core.BaseEvent | core.Interrupt | None]


def _sse(stream: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        stream, media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    )


class _Turn:
    """A gate may pause one foreground turn across multiple AG-UI runs."""

    def __init__(self, session: ForegroundSession, content: Content) -> None:
        self.output: Output = asyncio.Queue()
        self.message_id: str | None = None
        self.owner: asyncio.Task[Any] | None = None
        self.task = asyncio.create_task(session.run_turn(content, on_message=self.message, on_delta=self.delta))
        self.task.add_done_callback(lambda _: self.output.put_nowait(None))

    def delta(self, text: str) -> None:
        if not text:
            return
        if self.message_id is None:
            self.message_id = uuid4().hex
            self.output.put_nowait(core.TextMessageStartEvent(message_id=self.message_id, role="assistant"))
        self.output.put_nowait(core.TextMessageContentEvent(message_id=self.message_id, delta=text))

    def message(self, message: dict[str, Any]) -> None:
        # Match gate requests to the actual executing task, never a queued turn or a child worker.
        self.owner = asyncio.current_task()
        if message["role"] == "tool":
            self.output.put_nowait(
                core.ToolCallResultEvent(
                    message_id=uuid4().hex,
                    tool_call_id=message["tool_call_id"],
                    content=message["content"],
                    role="tool",
                )
            )
            return
        if self.message_id is None:
            self.delta(message.get("content") or "")
        parent = self.message_id or uuid4().hex
        if self.message_id is not None:
            self.output.put_nowait(core.TextMessageEndEvent(message_id=self.message_id))
            self.message_id = None
        for call in message.get("tool_calls", []):
            function = call["function"]
            self.output.put_nowait(
                core.ToolCallStartEvent(
                    tool_call_id=call["id"], tool_call_name=function["name"], parent_message_id=parent
                )
            )
            self.output.put_nowait(core.ToolCallArgsEvent(tool_call_id=call["id"], delta=function["arguments"]))
            self.output.put_nowait(core.ToolCallEndEvent(tool_call_id=call["id"]))


class AgUIService:
    def __init__(self, session: ForegroundSession, *, configured: bool = True) -> None:
        self.session = session
        self.configured = configured
        self.live = LiveSession(session)
        self.turns: set[_Turn] = set()
        self.paused: dict[str, _Turn] = {}

    def connect(self) -> StreamingResponse:
        return _sse(self.live.subscribe())

    def messages(self) -> JSONResponse:
        try:
            return JSONResponse({"threadId": "main", "messages": messages(self.session)})
        except HistoryError as exc:
            return JSONResponse({"code": exc.code, "message": exc.message}, status_code=500)
        except ValueError:
            return JSONResponse({"code": "invalid_history"}, status_code=500)

    def approval_requested(self, event: ApprovalRequestEvent) -> None:
        self.live.changed()
        for turn in self.turns:
            if turn.owner is asyncio.current_task():
                self.paused[event.request_id] = turn
                turn.output.put_nowait(interrupt(event))
                # Only a new run may consume results after the interrupt.
                turn.output = asyncio.Queue()
                break

    def _forget(self, turn: _Turn) -> None:
        self.turns.discard(turn)
        for key in [key for key, value in self.paused.items() if value is turn]:
            del self.paused[key]
        if not turn.task.cancelled():
            turn.task.exception()  # Also retrieve failures after an out-of-band WebSocket decision.

    async def close(self) -> None:
        self.live.closing = True
        self.live.changed()
        tasks = [turn.task for turn in self.turns]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def handle_request(self, request: Request) -> Response:
        if self.live.closing:
            return Response(status_code=503)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return Response(status_code=415)
        try:
            run = core.RunAgentInput.model_validate_json(await request.body())
        except ValidationError as exc:
            return Response(exc.json(include_input=False), media_type="application/json", status_code=422)

        if run.thread_id != "main":
            return JSONResponse({"code": "unknown_thread", "message": "Use threadId main"}, status_code=422)
        if run.resume:
            return self._resume(run)
        # Never accept previous history, tool results or instructions from the client.
        if len(run.messages) != 1 or not isinstance(run.messages[0], core.UserMessage):
            return JSONResponse({"code": "invalid_turn", "message": "Send one user message"}, status_code=422)
        try:
            content = to_openai(run.messages[0].content)
        except ValueError as exc:
            return JSONResponse({"code": "invalid_turn", "message": str(exc)}, status_code=422)
        if not self.configured:
            return JSONResponse(
                {"code": "llm_not_configured", "message": "LLM_BASE_URL and LLM_MODEL are required"}, status_code=503
            )
        return _sse(self._stream(run.run_id, content))

    def _resume(self, run: core.RunAgentInput) -> Response:
        if run.messages or not run.resume or len(run.resume) != 1:
            return JSONResponse({"code": "invalid_resume"}, status_code=422)
        entry = run.resume[0]
        if entry.status == "cancelled":
            approved = False
        elif isinstance(entry.payload, dict) and isinstance(entry.payload.get("approved"), bool):
            approved = entry.payload["approved"]
        else:
            return JSONResponse({"code": "invalid_decision"}, status_code=422)
        # Resolve immediately, outside the turn lock held by the waiting tool.
        gate = self.session.approval_gate
        if gate is None or not gate.resolve(entry.interrupt_id, approved):
            return JSONResponse({"code": "stale_interrupt"}, status_code=409)
        turn = self.paused.pop(entry.interrupt_id, None)
        return _sse(self._stream(run.run_id, None, turn, turn.output if turn else None))

    async def _stream(
        self, run_id: str, content: Content | None, turn: _Turn | None = None, output: Output | None = None
    ) -> AsyncIterator[str]:
        encode = EventEncoder().encode
        paused = False
        activity_id = uuid4().hex

        def progress(status: str, **detail: str) -> str:
            return encode(
                core.ActivitySnapshotEvent(
                    message_id=activity_id, activity_type="progress", content={"status": status, **detail}
                )
            )

        try:
            yield encode(core.RunStartedEvent(thread_id="main", run_id=run_id, protocol_version="1.0"))
            if content is not None and self.live.closing:
                yield encode(core.RunErrorEvent(code="shutdown", message="Server is stopping"))
                return
            if content is not None:
                turn = _Turn(self.session, content)
                self.turns.add(turn)
                turn.task.add_done_callback(lambda _: self._forget(turn))
                output = turn.output
            outcome: core.RunFinishedOutcome = core.RunFinishedSuccessOutcome()
            if turn is not None and output is not None:
                yield encode(core.StepStartedEvent(step_name="foreground"))
                yield progress("thinking")
                while (event := await output.get()) is not None:
                    if isinstance(event, core.Interrupt):
                        outcome = core.RunFinishedInterruptOutcome(interrupts=[event])
                        break
                    if isinstance(event, core.ToolCallStartEvent):
                        yield progress("tool", tool=event.tool_call_name)
                    yield encode(event)
                    if isinstance(event, core.ToolCallResultEvent):
                        yield progress("thinking")
                if not isinstance(outcome, core.RunFinishedInterruptOutcome):
                    if turn.task.cancelled():
                        outcome = core.RunFinishedCancelledOutcome()
                    else:
                        turn.task.result()
                yield progress("done")
                yield encode(core.StepFinishedEvent(step_name="foreground"))
            paused = isinstance(outcome, core.RunFinishedInterruptOutcome)
            yield encode(core.RunFinishedEvent(thread_id="main", run_id=run_id, outcome=outcome))
        except HistoryError as exc:
            yield encode(core.RunErrorEvent(code=exc.code, message=exc.message))
        except Exception:
            yield encode(core.RunErrorEvent(code="turn_failed", message="Foreground turn failed"))
        finally:
            if turn is not None and not paused and not turn.task.done():
                turn.task.cancel()
                await asyncio.gather(turn.task, return_exceptions=True)
