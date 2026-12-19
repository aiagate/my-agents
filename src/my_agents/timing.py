"""Local interval timing with anonymous IDs; measurement must never affect work.

Model and tool spans come from Pydantic AI's OpenTelemetry instrumentation and are
collected by a local-only span processor. No exporter or external destination is configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from time import monotonic
from typing import Any

from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import Status, StatusCode, get_current_span
from pydantic_ai.models.instrumented import InstrumentationSettings

_LOG = logging.getLogger("my_agents.timing")
_LOG.setLevel(logging.INFO)
_PROCESS_START = monotonic()
_SAFE_ID = re.compile(r"^[0-9a-f]{8,64}$")
_STATUSES = frozenset({"ok", "error", "cancelled", "failed"})
_MODEL_OPERATION = "chat"
_TOOL_OPERATION = "execute_tool"
_METADATA_PREFIX = "pydantic_ai.run.metadata."


def setup_local_logging() -> None:
    """Write timing JSON lines to the local process log without external exporters."""
    try:
        if _LOG.handlers:
            return
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        _LOG.addHandler(handler)
        _LOG.propagate = False
    except Exception:
        pass


def now() -> float:
    try:
        return monotonic()
    except Exception:
        return 0.0


def public_id(value: str | None) -> str | None:
    """Keep generated opaque IDs readable; hash any other caller-supplied value."""
    if not isinstance(value, str) or not value:
        return None
    try:
        if _SAFE_ID.fullmatch(value):
            return value
        return hashlib.sha256(("my-agents-timing:" + value).encode()).hexdigest()[:16]
    except Exception:
        return None


def span_metadata(
    *,
    actor: str,
    request_id: str | None,
    worker_id: str | None = None,
    parent_id: str | None = None,
) -> dict[str, str]:
    """Correlation fields carried in Pydantic AI run metadata onto instrumented spans."""
    values = {
        "actor": actor,
        "request_id": request_id,
        "worker_id": worker_id,
        "parent_id": parent_id,
    }
    return {key: value for key, value in values.items() if isinstance(value, str) and value}


def record(
    span: str,
    *,
    started: float,
    status: str = "ok",
    tool_span_id: str | None = None,
    request_id: str | None = None,
    worker_id: str | None = None,
    parent_id: str | None = None,
    event_id: str | None = None,
    actor: str | None = None,
    tool: str | None = None,
    seq: int | None = None,
    resumed: bool | None = None,
    event_type: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    time_to_first_chunk_ms: float | None = None,
) -> None:
    try:
        at_ms = (started - _PROCESS_START) * 1000
        duration_ms = (monotonic() - started) * 1000
        if span.startswith("sandbox_"):
            context = get_current_span().get_span_context()
            if context.is_valid:
                tool_span_id = f"{context.span_id:016x}"
        payload: dict[str, Any] = {
            "event": "timing",
            "source": "server",
            "clock": "monotonic",
            "span": span,
            "at_ms": round(max(0.0, float(at_ms)), 3),
            "duration_ms": round(max(0.0, float(duration_ms)), 3),
            "status": status if status in _STATUSES else "error",
        }
        for key, value in (
            ("request_id", request_id),
            ("worker_id", worker_id),
            ("parent_id", parent_id),
            ("event_id", event_id),
            ("actor", actor),
            ("tool", tool),
            ("tool_span_id", tool_span_id),
            ("seq", seq),
            ("resumed", resumed),
            ("event_type", event_type),
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("cache_read_tokens", cache_read_tokens),
            ("time_to_first_chunk_ms", time_to_first_chunk_ms),
        ):
            if value is not None:
                payload[key] = value
        _LOG.info(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    except Exception:
        pass


def mark_failure() -> None:
    """Mark a non-raising tool result as a failed span the standard instrumentation cannot see."""
    try:
        span = get_current_span()
        if span.is_recording():
            span.set_status(Status(StatusCode.ERROR))
    except Exception:
        pass


def supplement():
    """Distinguish model failure and cancellation that Pydantic AI can surface as a cancellation."""
    from pydantic_ai.capabilities import Hooks

    failed = {"model": False}

    async def model_error(ctx, *, request_context, error):
        failed["model"] = True
        raise error

    async def wrap_model_request(ctx, *, request_context, handler):
        failed["model"] = False
        try:
            return await handler(request_context)
        except asyncio.CancelledError:
            try:
                span = get_current_span()
                if span.is_recording():
                    attribute = "my_agents.timing.error" if failed["model"] else "my_agents.timing.cancelled"
                    span.set_attribute(attribute, True)
            except Exception:
                pass
            raise

    return Hooks(model_request=wrap_model_request, model_request_error=model_error)


def _metadata(attrs: Any, key: str) -> str | None:
    value = attrs.get(_METADATA_PREFIX + key)
    return value if isinstance(value, str) and value else None


def _status(span: ReadableSpan, operation: str, attrs: Any) -> str:
    if attrs.get("my_agents.timing.error"):
        return "error"
    for event in span.events:
        event_attrs = event.attributes or {}
        error_type = event_attrs.get("exception.type")
        if isinstance(error_type, str) and error_type.endswith("CancelledError"):
            return "cancelled"
    if span.status.status_code is StatusCode.ERROR:
        return "error"
    if attrs.get("my_agents.timing.cancelled"):
        return "cancelled"
    # A model span that ended without a response was cancelled (Pydantic AI records failures as ERROR).
    if operation == _MODEL_OPERATION and "gen_ai.response.model" not in attrs:
        return "cancelled"
    return "ok"


def _tokens(attrs: Any, key: str) -> int:
    value = attrs.get(f"gen_ai.usage.{key}_tokens")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _cache_read_tokens(attrs: Any) -> int | None:
    for key in ("gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.details.cache_read_tokens"):
        value = attrs.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


class _LocalSpanProcessor(SpanProcessor):
    """Convert Pydantic AI model/tool spans into the existing local timing JSON lines."""

    def __init__(self) -> None:
        self._seq: dict[tuple[int, str], int] = {}
        self._starts: dict[int, float] = {}

    def on_start(self, span, parent_context=None) -> None:
        # Use the same monotonic clock as the app, even across wall clock adjustments.
        self._starts[span.get_span_context().span_id] = now()

    def _next_seq(self, span: ReadableSpan, operation: str) -> int | None:
        context = span.context or span.get_span_context()
        parent = span.parent
        run_id = parent.span_id if parent is not None and parent.span_id else (context.span_id if context else 0)
        key = (run_id, operation)
        try:
            seq = self._seq.get(key, 0) + 1
            self._seq[key] = seq
            return seq
        except Exception:
            return None

    def on_end(self, span: ReadableSpan) -> None:
        try:
            context = span.get_span_context()
            if context is None:
                return
            span_id = context.span_id
            started = self._starts.pop(span_id, None)
            attrs = span.attributes or {}
            operation = attrs.get("gen_ai.operation.name")
            if not isinstance(operation, str):
                return
            if operation == "invoke_agent":
                for op in (_MODEL_OPERATION, _TOOL_OPERATION):
                    self._seq.pop((span_id, op), None)
                return
            if operation == _MODEL_OPERATION:
                span_name = "model_request"
            elif operation == _TOOL_OPERATION:
                # Argument-validation failures never reached the old tool execution timing.
                if attrs.get("pydantic_ai.tool.failure_stage") == "validation":
                    return
                span_name = "tool"
            else:
                return
            if not started:
                return
            status = _status(span, operation, attrs)
            extra: dict[str, Any] = {}
            if operation == _MODEL_OPERATION:
                # A completed response always records its model; tokens are then reported for every roundtrip.
                if status == "ok" and "gen_ai.response.model" in attrs:
                    extra["input_tokens"] = _tokens(attrs, "input")
                    extra["output_tokens"] = _tokens(attrs, "output")
                    # Pydantic AI 2.81 omits zero-valued cache reads, so absence stays missing instead of 0.
                    cache_read = _cache_read_tokens(attrs)
                    if cache_read is not None:
                        extra["cache_read_tokens"] = cache_read
                # Pydantic AI's streaming-only metric: first chunk surfaced to the consumer, text or tool call.
                # Non-streaming requests have no such attribute and are left absent.
                ttfc = attrs.get("gen_ai.response.time_to_first_chunk")
                if isinstance(ttfc, int | float) and not isinstance(ttfc, bool):
                    extra["time_to_first_chunk_ms"] = round(max(0.0, float(ttfc) * 1000), 3)
            tool_name = attrs.get("gen_ai.tool.name")
            record(
                span_name,
                started=started,
                tool_span_id=f"{span_id:016x}" if operation == _TOOL_OPERATION else None,
                status=status,
                request_id=_metadata(attrs, "request_id"),
                worker_id=_metadata(attrs, "worker_id"),
                parent_id=_metadata(attrs, "parent_id"),
                actor=_metadata(attrs, "actor"),
                tool=tool_name if operation == _TOOL_OPERATION and isinstance(tool_name, str) else None,
                seq=self._next_seq(span, operation),
                **extra,
            )
        except Exception:
            pass


_TRACER_PROVIDER = TracerProvider()
_TRACER_PROVIDER.add_span_processor(_LocalSpanProcessor())
INSTRUMENTATION = InstrumentationSettings(
    tracer_provider=_TRACER_PROVIDER,
    meter_provider=NoOpMeterProvider(),
    include_content=False,
    include_binary_content=False,
    include_model_request_parameters=False,
    include_message_history=False,
    span_metadata_keys=("request_id", "worker_id", "parent_id", "actor"),
)


class _Measurement:
    def __init__(self, span: str, fields: dict[str, Any]) -> None:
        self.span, self.fields = span, fields
        self.status: str | None = None
        self.started = now()

    def mark(self, status: str) -> None:
        self.status = status

    def finish(self, exc_type: type[BaseException] | None) -> None:
        try:
            if not self.started:
                return
            if self.status is not None:
                status = self.status
            elif exc_type is not None and issubclass(exc_type, asyncio.CancelledError):
                status = "cancelled"
            elif exc_type is not None:
                status = "error"
            else:
                status = "ok"
            record(
                self.span,
                started=self.started,
                status=status,
                **self.fields,
            )
        except Exception:
            pass


@contextmanager
def measure(span: str, **fields: Any) -> Generator[_Measurement]:
    item = _Measurement(span, fields)
    try:
        yield item
    except BaseException as exc:
        item.finish(type(exc))
        raise
    else:
        item.finish(None)
