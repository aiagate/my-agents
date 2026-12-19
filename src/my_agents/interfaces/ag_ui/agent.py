"""Translate AG-UI HTTP/SSE runs into turns on the single foreground session."""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import uuid4

from ag_ui import core
from ag_ui.encoder import EventEncoder
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from my_agents import timing
from my_agents.agents.conversation import ForegroundSession, HistoryError
from my_agents.execution.approval import ApprovalRequest
from my_agents.interfaces.attachments import AttachmentStore

from .live import LiveSession, interrupt, messages
from .media import validate_content
from .screenshots import find_screenshot, sanitize_tool_content

type Content = str | list[dict[str, Any]]
type Output = asyncio.Queue[core.BaseEvent | core.Interrupt | None]


def _sse(stream: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        stream, media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    )


class _Turn:
    """A gate may pause one foreground turn across multiple AG-UI runs."""

    def __init__(self, session: ForegroundSession, content: Content) -> None:
        self.id = uuid4().hex
        self.output: Output | None = None
        self.message_id: str | None = None
        self.done_at: float | None = None
        self.task = asyncio.create_task(
            session.run_turn(content, on_message=self.message, on_delta=self.delta, turn_id=self.id)
        )
        self.task.add_done_callback(self._finished)

    def _finished(self, _task: asyncio.Task) -> None:
        self.done_at = timing.now()
        self.emit(None)

    def emit(self, event: core.BaseEvent | core.Interrupt | None) -> None:
        if self.output is not None:
            self.output.put_nowait(event)

    def delta(self, text: str) -> None:
        if not text or self.output is None:
            return
        if self.message_id is None:
            self.message_id = uuid4().hex
            self.emit(core.TextMessageStartEvent(message_id=self.message_id, role="assistant"))
        self.emit(core.TextMessageContentEvent(message_id=self.message_id, delta=text))

    def message(self, message: dict[str, Any]) -> None:
        if self.output is None:
            self.message_id = None
            return
        if message["role"] == "tool":
            content = message["content"]
            if isinstance(content, str):
                content = sanitize_tool_content(content)
            self.emit(
                core.ToolCallResultEvent(
                    message_id=uuid4().hex,
                    tool_call_id=message["tool_call_id"],
                    content=content,
                    role="tool",
                )
            )
            return
        if self.message_id is None:
            self.delta(message.get("content") or "")
        parent = self.message_id or uuid4().hex
        if self.message_id is not None:
            self.emit(core.TextMessageEndEvent(message_id=self.message_id))
            self.message_id = None
        for call in message.get("tool_calls", []):
            function = call["function"]
            self.emit(
                core.ToolCallStartEvent(
                    tool_call_id=call["id"], tool_call_name=function["name"], parent_message_id=parent
                )
            )
            self.emit(core.ToolCallArgsEvent(tool_call_id=call["id"], delta=function["arguments"]))
            self.emit(core.ToolCallEndEvent(tool_call_id=call["id"]))


class AgUIService:
    def __init__(
        self,
        session: ForegroundSession,
        *,
        configured: bool = True,
        attachments: AttachmentStore | None = None,
    ) -> None:
        self.session = session
        self.configured = configured
        self.on_error: Callable[[str, BaseException], None] | None = None
        self.attachments = attachments
        self.live = LiveSession(session)
        self.turns: dict[str, _Turn] = {}
        self.paused: dict[str, _Turn] = {}

    def connect(self) -> StreamingResponse:
        return _sse(self.live.subscribe())

    def messages(self) -> JSONResponse:
        try:
            return JSONResponse(
                {"threadId": "main", "messages": messages(self.session)},
                headers={"Cache-Control": "no-store"},
            )
        except HistoryError as exc:
            return JSONResponse({"code": exc.code, "message": exc.message}, status_code=500)
        except ValueError:
            return JSONResponse({"code": "invalid_history"}, status_code=500)

    def screenshot(self, key: str) -> Response:
        try:
            for _, entry in self.session.visible_messages():
                if entry["role"] != "tool" or not isinstance(entry.get("content"), str):
                    continue
                if found := find_screenshot(entry["content"], key):
                    media_type, raw = found
                    return Response(
                        raw,
                        media_type=media_type,
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
                    )
        except HistoryError as exc:
            return JSONResponse({"code": exc.code, "message": exc.message}, status_code=500)
        except ValueError:
            return JSONResponse({"code": "invalid_history"}, status_code=500)
        return JSONResponse(
            {"code": "screenshot_not_found", "message": "Screenshot is not in history"}, status_code=404
        )

    def approval_requested(self, event: ApprovalRequest) -> None:
        self.live.changed()
        turn = self.turns.get(self.session.snapshot().active_turn_id or "")
        if turn is not None and event.task_id == turn.id:
            self.paused[event.request_id] = turn
            turn.emit(interrupt(event))
            # Only a new run may consume results after the interrupt.
            turn.output = None

    async def stop(self, turn_id: str) -> Response:
        if not await self.session.stop_turn(turn_id):
            return JSONResponse({"code": "stale_turn"}, status_code=409)
        return Response(status_code=204)

    def _forget(self, turn: _Turn) -> None:
        del self.turns[turn.id]
        for key in [key for key, value in self.paused.items() if value is turn]:
            del self.paused[key]
        # A disconnected client won't receive RUN_ERROR or a cancelled outcome.
        previous = self.live.last_outcome
        if turn.task.cancelled():
            self.live.last_outcome = "cancelled"
        elif (exc := turn.task.exception()) is not None:
            self.live.last_outcome = "failed"
            if self.on_error:
                self.on_error(exc.code if isinstance(exc, HistoryError) else "turn_failed", exc)
        else:
            self.live.last_outcome = None
        if self.live.last_outcome != previous:
            self.live.changed()

    async def close(self) -> None:
        self.live.closing = True
        self.live.changed()
        tasks = [turn.task for turn in self.turns.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def handle_request(self, request: Request) -> Response:
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return Response(status_code=415)
        try:
            run = core.RunAgentInput.model_validate_json(await request.body())
        except ValidationError as exc:
            return Response(exc.json(include_input=False), media_type="application/json", status_code=422)

        # Shutdown may have started while the request body was in flight.
        if self.live.closing:
            return Response(status_code=503)
        if run.thread_id != "main":
            return JSONResponse({"code": "unknown_thread", "message": "Use threadId main"}, status_code=422)
        if run.resume:
            return self._resume(run)
        # Never accept previous history, tool results or instructions from the client.
        if len(run.messages) != 1 or not isinstance(run.messages[0], core.UserMessage):
            return JSONResponse({"code": "invalid_turn", "message": "Send one user message"}, status_code=422)
        try:
            content = validate_content(run.messages[0].content, self.attachments)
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
        if not self.session.resolve_approval(entry.interrupt_id, approved):
            return JSONResponse({"code": "stale_interrupt"}, status_code=409)
        turn = self.paused.pop(entry.interrupt_id, None)
        return _sse(self._stream(run.run_id, None, turn))

    def _stream(self, run_id: str, content: Content | None, turn: _Turn | None = None) -> AsyncIterator[str]:
        # Accept the work before the first network write. The HTTP stream only observes it.
        if content is not None:
            turn = _Turn(self.session, content)
            self.turns[turn.id] = turn
            turn.task.add_done_callback(lambda _: self._forget(turn))
        output: Output | None = None
        if turn is not None:
            output = turn.output = asyncio.Queue()
        return self._events(run_id, turn, output)

    async def _events(self, run_id: str, turn: _Turn | None, output: Output | None) -> AsyncIterator[str]:
        encode = EventEncoder().encode
        activity_id = uuid4().hex

        def progress(status: str, **detail: str) -> str:
            return encode(
                core.ActivitySnapshotEvent(
                    message_id=activity_id, activity_type="progress", content={"status": status, **detail}
                )
            )

        try:
            yield encode(core.RunStartedEvent(thread_id="main", run_id=run_id, protocol_version="1.0"))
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
                        if turn.message_id is not None:
                            yield encode(core.TextMessageEndEvent(message_id=turn.message_id))
                        outcome = core.RunFinishedCancelledOutcome()
                    else:
                        turn.task.result()
                yield progress("done")
                yield encode(core.StepFinishedEvent(step_name="foreground"))
            yield encode(core.RunFinishedEvent(thread_id="main", run_id=run_id, outcome=outcome))
        except HistoryError as exc:
            yield encode(core.RunErrorEvent(code=exc.code, message=exc.message))
        except Exception:
            yield encode(core.RunErrorEvent(code="turn_failed", message="Foreground turn failed"))
        finally:
            if turn is not None and turn.done_at is not None:
                if turn.task.cancelled():
                    delivery_status = "cancelled"
                elif turn.task.exception() is not None:
                    delivery_status = "error"
                else:
                    delivery_status = "ok"
                timing.record(
                    "delivery",
                    started=turn.done_at,
                    status=delivery_status,
                    request_id=timing.public_id(turn.id),
                    actor="delivery",
                    event_type="ag_ui",
                )
            if turn is not None and turn.output is output:
                turn.output = None
