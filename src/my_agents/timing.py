"""Local interval timing with anonymous IDs; measurement must never affect work.

Model and tool spans come from Pydantic AI's OpenTelemetry instrumentation and are
collected by a local-only span processor. No exporter or external destination is configured.

Retry observation (local JSON only):
- Communication retries: each OpenAI SDK HTTP attempt is observed at `AsyncOpenAI._send_request`.
  Failed attempts and retry successes are `model_attempt` records; a `model_request` with retries
  carries `http_attempts`, `retry_count`, `first_error_kind`, `retry_outcome`,
  `same_kind_repeats`, `recovered_attempt`, and `added_ms`. `added_ms` is elapsed time before the
  final successful attempt when recovered, or elapsed time after the first failed attempt when
  not recovered. Failed HTTP attempts report no token usage, so extra tokens for communication
  retries are unknown (absent), not zero.
- Pydantic AI validation retries: tool argument validation failures and output validation/no-output
  rejections are `retry` records with `retry_kind` (`tool_validation` or `output_validation`),
  `retry_cause`, `attempt` (1-based retry attempt, including the failing attempt that exceeded the
  budget), `max_retries`, `model_seq` (originating model_request `seq`), and `outcome`:
  `recovered` (the immediate retry response validated the same tool or was accepted as output),
  `repeated` (the retry response failed validation again; compare `retry_cause` across attempts
  for same-kind repeats), `exhausted` (the retry budget was exceeded), `cancelled` (the run/task
  was cancelled before resolution), or `unconfirmed` (no direct recovery was observed; e.g. the
  model switched tools, produced a normal final reply, or the run failed elsewhere). Multiple
  failed calls in one model response produce one `retry` record per failed call, while the next
  regeneration is one `model_request`
  with `retry_inputs` equal to the number of retried parts it carried; normal next model calls
  have no `retry_inputs`. Additional tokens/time for regeneration are aggregated from those
  `model_request` records (`input_tokens`, `output_tokens`, `duration_ms`). Records missing a
  field mean the value was not observable; they never stand in for zero.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Any

from openai import AsyncOpenAI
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
_METADATA_KEYS = ("request_id", "worker_id", "parent_id", "actor")
_ATTR_PREFIX = "my_agents.timing."

_RUN_STATE: contextvars.ContextVar[_RunState | None] = contextvars.ContextVar("my_agents_timing_run", default=None)
_TRACKERS: dict[str, _AttemptTracker] = {}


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
    model_span_id: str | None = None,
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
    error_kind: str | None = None,
    retry_kind: str | None = None,
    retry_cause: str | None = None,
    attempt: int | None = None,
    max_retries: int | None = None,
    outcome: str | None = None,
    http_attempts: int | None = None,
    retry_count: int | None = None,
    first_error_kind: str | None = None,
    retry_outcome: str | None = None,
    recovered_attempt: int | None = None,
    added_ms: float | None = None,
    same_kind_repeats: int | None = None,
    retry_inputs: int | None = None,
    model_seq: int | None = None,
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
            ("model_span_id", model_span_id),
            ("seq", seq),
            ("resumed", resumed),
            ("event_type", event_type),
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("cache_read_tokens", cache_read_tokens),
            ("time_to_first_chunk_ms", time_to_first_chunk_ms),
            ("error_kind", error_kind),
            ("retry_kind", retry_kind),
            ("retry_cause", retry_cause),
            ("attempt", attempt),
            ("max_retries", max_retries),
            ("outcome", outcome),
            ("http_attempts", http_attempts),
            ("retry_count", retry_count),
            ("first_error_kind", first_error_kind),
            ("retry_outcome", retry_outcome),
            ("recovered_attempt", recovered_attempt),
            ("added_ms", added_ms),
            ("same_kind_repeats", same_kind_repeats),
            ("retry_inputs", retry_inputs),
            ("model_seq", model_seq),
        ):
            if value is not None:
                payload[key] = value
        _LOG.info(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    except Exception:
        pass


def _http_error_kind(status: Any) -> str:
    if isinstance(status, bool) or not isinstance(status, int):
        return "http_error"
    if status == 408:
        return "http_408"
    if status == 409:
        return "http_409"
    if status == 429:
        return "http_429"
    if 500 <= status <= 599:
        return "http_5xx"
    if 400 <= status <= 499:
        return "http_4xx"
    return "http_error"


def _communication_error_kind(exc: BaseException) -> str:
    try:
        if isinstance(exc, asyncio.CancelledError):
            return "cancelled"
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
            return _http_error_kind(status)
        name = type(exc).__name__
        if isinstance(exc, TimeoutError) or "Timeout" in name:
            return "timeout"
        if isinstance(exc, ConnectionError) or "Connect" in name or "SSL" in name:
            return "connection"
        # httpx2 raises these without a ConnectionError subclass in some paths.
        if name in {"ReadError", "WriteError", "NetworkError", "ProtocolError", "ProxyError"}:
            return "connection"
    except Exception:
        pass
    return "other"


def classify_error(exc: BaseException) -> str:
    """Classify an error into a safe enum without logging its text."""
    try:
        name = type(exc).__name__
        if name == "UnexpectedModelBehavior":
            message = str(exc)
            if "Exceeded maximum output retries" in message:
                return "output_retry_exhausted"
            if "exceeded max retries count of" in message:
                return "tool_retry_exhausted"
            if "empty summary" in message:
                return "compaction_empty_summary"
            if "unique `tool_call_id`" in message:
                return "duplicate_tool_call_id"
            return "unexpected_model_behavior"
        if name == "IncompleteToolCall":
            return "incomplete_tool_call"
        if name == "UsageLimitExceeded":
            return "usage_limit_exceeded"
        if name in {"ModelRetry", "ToolFailed"}:
            return "model_retry" if name == "ModelRetry" else "tool_failed"
        model_error_kinds = {
            "ModelRateLimitError": "rate_limit",
            "ModelServerError": "server_error",
            "ModelUnavailableError": "unavailable",
            "ModelOverloadedError": "overloaded",
            "ModelQuotaExceededError": "quota_exceeded",
            "ModelAuthenticationError": "authentication",
            "ModelNotFoundError": "not_found",
            "ModelRequestRejectedError": "request_rejected",
            "ModelContextWindowExceededError": "context_window_exceeded",
            "ModelSchemaTooComplexError": "schema_too_complex",
            "ModelInvalidResponseError": "invalid_response",
            "ModelEmptyResponseError": "empty_response",
        }
        if name in model_error_kinds:
            return model_error_kinds[name]
        kind = _communication_error_kind(exc)
        if kind != "other":
            return kind
        if isinstance(exc, TimeoutError):
            return "timeout"
        if isinstance(exc, ConnectionError):
            return "connection"
    except Exception:
        pass
    return "other"


def _exhausted_output_max_retries(exc: BaseException) -> int | None:
    try:
        if type(exc).__name__ != "UnexpectedModelBehavior":
            return None
        match = re.search(r"Exceeded maximum output retries \((\d+)\)", str(exc))
        if match:
            return int(match.group(1))
    except Exception:
        pass
    return None


def mark_failure() -> None:
    """Mark a non-raising tool result as a failed span the standard instrumentation cannot see."""
    try:
        span = get_current_span()
        if span.is_recording():
            span.set_status(Status(StatusCode.ERROR))
    except Exception:
        pass


def _set_span_attribute(key: str, value: Any) -> None:
    try:
        span = get_current_span()
        if span.is_recording():
            span.set_attribute(key, value)
    except Exception:
        pass


@dataclass(slots=True)
class _Attempt:
    attempt: int
    started: float
    ended: float
    status: str
    error_kind: str | None
    max_retries: int | None


class _AttemptTracker:
    def __init__(self, context: dict[str, Any] | None = None) -> None:
        self.attempts: list[_Attempt] = []
        self.max_retries: int | None = None
        self.context: dict[str, Any] = context or {}

    def add(
        self,
        attempt: int,
        started: float,
        ended: float,
        status: str,
        error_kind: str | None,
        max_retries: int | None,
    ) -> None:
        if isinstance(max_retries, int) and not isinstance(max_retries, bool) and max_retries >= 0:
            self.max_retries = max_retries
        self.attempts.append(_Attempt(attempt, started, ended, status, error_kind, max_retries))

    def summary(self, *, succeeded: bool, cancelled: bool, ended: float) -> dict[str, Any]:
        attempts = self.attempts
        if not attempts:
            return {}
        failed = [item for item in attempts if item.status != "ok"]
        if not failed and len(attempts) == 1:
            return {}
        first_kind = failed[0].error_kind if failed else None
        same_repeats = sum(1 for item in failed[1:] if item.error_kind == first_kind)
        max_attempts = self.max_retries + 1 if isinstance(self.max_retries, int) and self.max_retries >= 0 else None
        last_attempt = attempts[-1].attempt
        if succeeded:
            outcome = "recovered" if len(attempts) > 1 or failed else "ok"
            recovered_attempt = last_attempt if outcome == "recovered" else None
            added_ms = max(0.0, (attempts[-1].started - attempts[0].started) * 1000) if len(attempts) > 1 else 0.0
        else:
            recovered_attempt = None
            if cancelled:
                outcome = "cancelled"
            elif max_attempts is not None and last_attempt >= max_attempts:
                outcome = "exhausted"
            else:
                outcome = "failed"
            if len(attempts) > 1:
                added_ms = max(0.0, (attempts[-1].ended - attempts[0].ended) * 1000)
            elif failed and cancelled:
                added_ms = max(0.0, (ended - attempts[0].ended) * 1000)
            else:
                added_ms = 0.0
        result: dict[str, Any] = {
            "http_attempts": len(attempts),
            "retry_count": max(0, len(attempts) - 1),
            "first_error_kind": first_kind,
            "retry_outcome": outcome,
            "same_kind_repeats": same_repeats,
            "added_ms": round(added_ms, 3),
            "error_kind": failed[-1].error_kind if failed and outcome != "recovered" else None,
        }
        if recovered_attempt is not None:
            result["recovered_attempt"] = recovered_attempt
        return result


@dataclass(slots=True)
class _PendingRetry:
    kind: str
    cause: str
    tool: str | None
    attempt: int | None
    max_retries: int | None
    model_seq: int | None
    started: float
    metadata: dict[str, str]


def _retry_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(metadata, dict):
        return {}
    return {key: value for key in _METADATA_KEYS if isinstance((value := metadata.get(key)), str) and value}


class _RunState:
    def __init__(self, metadata: dict[str, Any] | None) -> None:
        self.metadata = _retry_metadata(metadata)
        self.model_seq = 0
        self.last_model_seq = 0
        self.seen_retry_parts: set[int] = set()
        self.pending: list[_PendingRetry] = []
        self.output_attempt_seen = 0
        self.output_max_retries: int | None = None

    def next_model_seq(self) -> int:
        self.model_seq += 1
        self.last_model_seq = self.model_seq
        return self.model_seq

    def _emit(self, pending: _PendingRetry, outcome: str) -> None:
        record(
            "retry",
            started=pending.started,
            status="cancelled" if outcome == "cancelled" else "error",
            retry_kind=pending.kind,
            retry_cause=pending.cause,
            tool=pending.tool,
            attempt=pending.attempt,
            max_retries=pending.max_retries,
            model_seq=pending.model_seq,
            outcome=outcome,
            request_id=pending.metadata.get("request_id"),
            worker_id=pending.metadata.get("worker_id"),
            parent_id=pending.metadata.get("parent_id"),
            actor=pending.metadata.get("actor"),
        )

    def resolve(self, predicate, outcome: str) -> None:
        remaining: list[_PendingRetry] = []
        for pending in self.pending:
            try:
                match = predicate(pending)
            except Exception:
                match = False
            if match:
                try:
                    self._emit(pending, outcome)
                except Exception:
                    pass
            else:
                remaining.append(pending)
        self.pending = remaining

    def record_tool_failure(self, ctx: Any, tool: str, error: BaseException) -> None:
        cause = "validation_error"
        try:
            from pydantic import ValidationError

            if not isinstance(error, ValidationError):
                name = type(error).__name__
                cause = (
                    "unknown_tool"
                    if name == "_UnknownTool"
                    else "unavailable_tool"
                    if name == "_ToolUnavailable"
                    else "model_retry"
                )
        except Exception:
            cause = "validation_error"
        prev = getattr(ctx, "retry", None)
        max_retries = getattr(ctx, "max_retries", None)
        if isinstance(prev, bool) or not isinstance(prev, int) or prev < 0:
            prev = None
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            max_retries = None
        attempt = prev + 1 if prev is not None else None
        seq = self.last_model_seq or None
        if seq is not None:
            self.resolve(
                lambda item: (
                    item.kind == "tool_validation"
                    and item.tool == tool
                    and item.model_seq is not None
                    and item.model_seq < seq
                ),
                "repeated",
            )
        pending = _PendingRetry(
            kind="tool_validation",
            cause=cause,
            tool=tool,
            attempt=attempt,
            max_retries=max_retries,
            model_seq=seq,
            started=now(),
            metadata=self.metadata,
        )
        exhausted = max_retries is not None and attempt is not None and attempt > max_retries
        if exhausted:
            self._emit(pending, "exhausted")
        else:
            self.pending.append(pending)

    def tool_validated(self, tool: str) -> None:
        seq = self.last_model_seq
        self.resolve(
            lambda item: (
                item.kind == "tool_validation"
                and item.tool == tool
                and item.model_seq is not None
                and item.model_seq == seq - 1
            ),
            "recovered",
        )

    def record_output_part(
        self,
        *,
        cause: str,
        attempt: int | None,
        max_retries: int | None,
        model_seq: int | None,
        from_tool: bool = False,
        tool: str | None = None,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            max_retries = None
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0:
            attempt = None
        exhausted = from_tool and attempt is None
        if attempt is not None and max_retries is not None and attempt > max_retries:
            exhausted = True
        pending = _PendingRetry(
            kind="output_validation",
            cause=cause,
            tool=tool,
            attempt=attempt,
            max_retries=max_retries,
            model_seq=model_seq,
            started=now(),
            metadata=self.metadata,
        )
        if exhausted:
            self._emit(pending, "exhausted")
        else:
            self.pending.append(pending)

    def emit_output_exhausted(self, *, max_retries: int | None, model_seq: int | None) -> None:
        latest: _PendingRetry | None = None
        for item in reversed(self.pending):
            if item.kind == "output_validation":
                latest = item
                break
        if latest is not None:
            self.resolve(lambda item: item is latest, "repeated")
            attempt = latest.attempt + 1 if isinstance(latest.attempt, int) else None
            if max_retries is None:
                max_retries = latest.max_retries
        else:
            attempt = max_retries + 1 if max_retries is not None else None
        pending = _PendingRetry(
            kind="output_validation",
            cause="unknown",
            tool=None,
            attempt=attempt,
            max_retries=max_retries,
            model_seq=model_seq if model_seq is not None else (latest.model_seq if latest is not None else None),
            started=now(),
            metadata=self.metadata,
        )
        self._emit(pending, "exhausted")

    def after_model_response(self, response: Any) -> None:
        seq = self.last_model_seq
        try:
            tool_names = {
                call.tool_name
                for call in (getattr(response, "tool_calls", None) or ())
                if isinstance(call.tool_name, str)
            }
        except Exception:
            tool_names = set()

        def stale_tool(item: _PendingRetry) -> bool:
            if item.kind != "tool_validation" or item.model_seq is None:
                return False
            if item.model_seq == seq - 1 and item.tool in tool_names:
                return False
            return item.model_seq < seq

        self.resolve(stale_tool, "unconfirmed")

    def before_model_request(self, seq: int, request_context: Any) -> None:
        try:
            from pydantic_ai.messages import ModelRequest, RetryFeedbackPart, ToolReturnPart

            messages = getattr(request_context, "messages", None) or ()
            last = messages[-1] if messages else None
            if not isinstance(last, ModelRequest):
                if seq > 1:
                    self.resolve(
                        lambda item: (
                            item.kind == "output_validation" and item.model_seq is not None and item.model_seq < seq - 1
                        ),
                        "recovered",
                    )
                return
            causes: list[str] = []
            output_parts: list[tuple[str, int | None, int | None, bool, str | None]] = []
            for part in last.parts:
                if id(part) in self.seen_retry_parts:
                    continue
                cause: str | None = None
                attempt: int | None = None
                max_retries: int | None = None
                is_output = False
                tool_name: str | None = None
                if isinstance(part, RetryFeedbackPart) and part.retry is not None:
                    cause = part.retry.cause
                    attempt = part.retry.attempt
                    max_retries = part.retry.max_retries
                    is_output = True
                elif isinstance(part, ToolReturnPart) and part.outcome == "retried" and part.retry is not None:
                    cause = part.retry.cause
                    attempt = part.retry.attempt
                    max_retries = part.retry.max_retries
                    if getattr(part, "tool_kind", None) == "output":
                        is_output = True
                        tool_name = part.tool_name if isinstance(part.tool_name, str) else None
                if cause is None:
                    continue
                self.seen_retry_parts.add(id(part))
                causes.append(cause)
                if is_output:
                    output_parts.append((cause, attempt, max_retries, tool_name is not None, tool_name))
            if output_parts:
                self.resolve(
                    lambda item: (
                        item.kind == "output_validation" and item.model_seq is not None and item.model_seq < seq - 1
                    ),
                    "repeated",
                )
                origin_seq = seq - 1 if seq > 1 else None
                for cause, attempt, max_retries, from_tool, tool_name in output_parts:
                    self.record_output_part(
                        cause=cause,
                        attempt=attempt,
                        max_retries=max_retries,
                        model_seq=origin_seq,
                        from_tool=from_tool,
                        tool=tool_name,
                    )
            elif seq > 1:
                self.resolve(
                    lambda item: (
                        item.kind == "output_validation" and item.model_seq is not None and item.model_seq < seq - 1
                    ),
                    "recovered",
                )
            if causes:
                _set_span_attribute(_ATTR_PREFIX + "retry_inputs", len(causes))
                _set_span_attribute(_ATTR_PREFIX + "retry_cause", causes[0])
        except Exception:
            pass

    def finish(
        self,
        *,
        cancelled: bool,
        succeeded: bool,
        error_kind: str | None,
        error_max_retries: int | None = None,
    ) -> None:
        if cancelled:
            self.resolve(lambda _item: True, "cancelled")
        elif succeeded:
            self.resolve(lambda item: item.kind == "output_validation", "recovered")
            self.resolve(lambda item: item.kind == "tool_validation", "unconfirmed")
        elif error_kind == "output_retry_exhausted":
            self.emit_output_exhausted(max_retries=error_max_retries, model_seq=self.last_model_seq or None)
            self.resolve(lambda _item: True, "unconfirmed")
        else:
            self.resolve(lambda _item: True, "unconfirmed")


def _request_attempt_number(request: Any, tracker: _AttemptTracker | None) -> int:
    try:
        raw = request.headers.get("x-stainless-retry-count")
        if isinstance(raw, str):
            value = int(raw)
            if 0 <= value <= 1000:
                return value + 1
    except Exception:
        pass
    return (len(tracker.attempts) + 1) if tracker is not None else 1


def _log_attempt(context: dict[str, Any] | None, item: _Attempt) -> None:
    if item.status == "ok" and item.attempt <= 1:
        return
    try:
        record(
            "model_attempt",
            started=item.started,
            status=item.status,
            attempt=item.attempt,
            error_kind=item.error_kind if item.status != "ok" else None,
            model_span_id=context.get("model_span_id") if isinstance(context, dict) else None,
            request_id=context.get("request_id") if isinstance(context, dict) else None,
            worker_id=context.get("worker_id") if isinstance(context, dict) else None,
            parent_id=context.get("parent_id") if isinstance(context, dict) else None,
            actor=context.get("actor") if isinstance(context, dict) else None,
        )
    except Exception:
        pass


class TimedAsyncOpenAI(AsyncOpenAI):
    """Observe SDK attempts without adding retries, global patches, or changing behavior."""

    async def _send_request(self, request: Any, *, stream: bool, **kwargs: Any) -> Any:
        span_id = _model_span_id()
        tracker = _TRACKERS.get(span_id) if span_id is not None else None
        if not isinstance(tracker, _AttemptTracker):
            return await super()._send_request(request, stream=stream, **kwargs)
        context = tracker.context
        attempt = _request_attempt_number(request, tracker)
        started = now()
        max_retries = getattr(self, "max_retries", None)
        try:
            response = await super()._send_request(request, stream=stream, **kwargs)
        except BaseException as exc:
            ended = now()
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            kind = "cancelled" if status == "cancelled" else _communication_error_kind(exc)
            try:
                tracker.add(attempt, started, ended, status, kind, max_retries)
                _log_attempt(context, tracker.attempts[-1])
            except Exception:
                pass
            raise
        else:
            ended = now()
            try:
                status_code = getattr(response, "status_code", None)
                if isinstance(status_code, int) and not isinstance(status_code, bool) and status_code >= 400:
                    kind = _http_error_kind(status_code)
                    tracker.add(attempt, started, ended, "error", kind, max_retries)
                else:
                    tracker.add(attempt, started, ended, "ok", None, max_retries)
                _log_attempt(context, tracker.attempts[-1])
            except Exception:
                pass
            return response


def _model_span_id() -> str | None:
    try:
        context = get_current_span().get_span_context()
        if context.is_valid and context.span_id:
            return f"{context.span_id:016x}"
    except Exception:
        pass
    return None


def supplement():
    """Distinguish model failure and cancellation that Pydantic AI can surface as a cancellation."""
    from pydantic_ai.capabilities import Hooks

    failed = {"model": False}

    async def model_error(ctx, *, request_context, error):
        failed["model"] = True
        try:
            _set_span_attribute(_ATTR_PREFIX + "error_kind", classify_error(error))
        except Exception:
            pass
        raise error

    async def wrap_model_request(ctx, *, request_context, handler):
        failed["model"] = False
        tracker: _AttemptTracker | None = None
        span_id: str | None = None
        try:
            state = _RUN_STATE.get()
            span_id = _model_span_id()
            seq = state.next_model_seq() if state is not None else None
            if seq is not None:
                _set_span_attribute(_ATTR_PREFIX + "model_seq", seq)
            metadata = state.metadata if state is not None else _retry_metadata(getattr(ctx, "metadata", None))
            context = {
                "request_id": metadata.get("request_id"),
                "worker_id": metadata.get("worker_id"),
                "parent_id": metadata.get("parent_id"),
                "actor": metadata.get("actor"),
                "model_span_id": span_id,
            }
            tracker = _AttemptTracker(context)
            if span_id is not None:
                _TRACKERS[span_id] = tracker
        except Exception:
            tracker = None
        succeeded = False
        cancelled = False
        try:
            result = await handler(request_context)
            succeeded = True
            return result
        except asyncio.CancelledError:
            cancelled = True
            try:
                span = get_current_span()
                if span.is_recording():
                    attribute = _ATTR_PREFIX + ("error" if failed["model"] else "cancelled")
                    span.set_attribute(attribute, True)
            except Exception:
                pass
            raise
        finally:
            try:
                if isinstance(tracker, _AttemptTracker):
                    summary = tracker.summary(succeeded=succeeded, cancelled=cancelled, ended=now())
                    for key, value in summary.items():
                        if value is not None:
                            _set_span_attribute(_ATTR_PREFIX + key, value)
            except Exception:
                pass
            try:
                if span_id is not None:
                    _TRACKERS.pop(span_id, None)
            except Exception:
                pass

    async def wrap_run(ctx, *, handler):
        try:
            state = _RunState(getattr(ctx, "metadata", None))
            token = _RUN_STATE.set(state)
        except Exception:
            state = None
            token = None
        succeeded = False
        cancelled = False
        error_kind: str | None = None
        error_max_retries: int | None = None
        try:
            result = await handler()
            succeeded = True
            return result
        except asyncio.CancelledError:
            cancelled = True
            raise
        except BaseException as exc:
            error_kind = classify_error(exc)
            if error_kind == "output_retry_exhausted":
                error_max_retries = _exhausted_output_max_retries(exc)
            raise
        finally:
            if state is not None:
                try:
                    state.finish(
                        cancelled=cancelled,
                        succeeded=succeeded,
                        error_kind=error_kind,
                        error_max_retries=error_max_retries,
                    )
                except Exception:
                    pass
            if token is not None:
                try:
                    _RUN_STATE.reset(token)
                except Exception:
                    pass

    async def before_model_request(ctx, request_context):
        try:
            state = _RUN_STATE.get()
            if state is not None:
                state.before_model_request(state.last_model_seq, request_context)
        except Exception:
            pass
        return request_context

    async def after_model_request(ctx, *, request_context, response):
        try:
            state = _RUN_STATE.get()
            if state is not None:
                state.after_model_response(response)
        except Exception:
            pass
        return response

    async def after_tool_validate(ctx, *, call, tool_def, args):
        try:
            state = _RUN_STATE.get()
            if state is not None and isinstance(call.tool_name, str):
                state.tool_validated(call.tool_name)
        except Exception:
            pass
        return args

    async def on_tool_validate_error(ctx, *, call, tool_def, args, error):
        try:
            state = _RUN_STATE.get()
            if state is not None and isinstance(call.tool_name, str):
                state.record_tool_failure(ctx, call.tool_name, error)
        except Exception:
            pass
        raise error

    hooks = Hooks(
        run=wrap_run,
        model_request=wrap_model_request,
        model_request_error=model_error,
        before_model_request=before_model_request,
        after_model_request=after_model_request,
        after_tool_validate=after_tool_validate,
        tool_validate_error=on_tool_validate_error,
    )

    return hooks


def _metadata(attrs: Any, key: str) -> str | None:
    value = attrs.get(_METADATA_PREFIX + key)
    return value if isinstance(value, str) and value else None


def _status(span: ReadableSpan, operation: str, attrs: Any) -> str:
    if attrs.get(_ATTR_PREFIX + "error"):
        return "error"
    for event in span.events:
        event_attrs = event.attributes or {}
        error_type = event_attrs.get("exception.type")
        if isinstance(error_type, str) and error_type.endswith("CancelledError"):
            return "cancelled"
    if span.status.status_code is StatusCode.ERROR:
        return "error"
    if attrs.get(_ATTR_PREFIX + "cancelled"):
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


def _int_attr(attrs: Any, key: str) -> int | None:
    value = attrs.get(_ATTR_PREFIX + key)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _float_attr(attrs: Any, key: str) -> float | None:
    value = attrs.get(_ATTR_PREFIX + key)
    return round(float(value), 3) if isinstance(value, int | float) and not isinstance(value, bool) else None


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
            seq = None
            if operation == _MODEL_OPERATION:
                span_seq = _int_attr(attrs, "model_seq")
                seq = span_seq if span_seq is not None else self._next_seq(span, operation)
                extra["model_span_id"] = f"{span_id:016x}"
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
                retry_inputs = _int_attr(attrs, "retry_inputs")
                if retry_inputs is not None and retry_inputs > 0:
                    extra["retry_inputs"] = retry_inputs
                    cause = attrs.get(_ATTR_PREFIX + "retry_cause")
                    if isinstance(cause, str) and cause:
                        extra["retry_cause"] = cause
                for key in (
                    "http_attempts",
                    "retry_count",
                    "same_kind_repeats",
                    "recovered_attempt",
                ):
                    value = _int_attr(attrs, key)
                    if value is not None:
                        extra[key] = value
                for key in ("first_error_kind", "retry_outcome"):
                    raw = attrs.get(_ATTR_PREFIX + key)
                    if isinstance(raw, str) and raw:
                        extra[key] = raw
                added = _float_attr(attrs, "added_ms")
                if added is not None:
                    extra["added_ms"] = added
                error_kind = attrs.get(_ATTR_PREFIX + "error_kind")
                if isinstance(error_kind, str) and error_kind:
                    extra["error_kind"] = error_kind
            else:
                seq = self._next_seq(span, operation)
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
                seq=seq,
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
