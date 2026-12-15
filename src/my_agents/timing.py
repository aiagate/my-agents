"""Local interval timing with anonymous IDs; measurement must never affect work."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from time import monotonic
from typing import Any

_LOG = logging.getLogger("my_agents.timing")
_LOG.setLevel(logging.INFO)
_PROCESS_START = monotonic()
_SAFE_ID = re.compile(r"^[0-9a-f]{8,64}$")
_STATUSES = frozenset({"ok", "error", "cancelled", "failed"})
_WEB_FAILURE_PREFIXES = (
    "Search failed.",
    "Page unavailable or blocked.",
    "URL not returned by search",
    "Not a text page.",
)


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
    except BaseException:
        return 0.0


def public_id(value: str | None) -> str | None:
    """Keep generated opaque IDs readable; hash any other caller-supplied value."""
    if not isinstance(value, str) or not value:
        return None
    try:
        if _SAFE_ID.fullmatch(value):
            return value
        return hashlib.sha256(("my-agents-timing:" + value).encode()).hexdigest()[:16]
    except BaseException:
        return None


def record(
    span: str,
    *,
    duration_ms: float,
    status: str = "ok",
    at_ms: float | None = None,
    request_id: str | None = None,
    worker_id: str | None = None,
    parent_id: str | None = None,
    event_id: str | None = None,
    actor: str | None = None,
    tool: str | None = None,
    seq: int | None = None,
    resumed: bool | None = None,
    event_type: str | None = None,
) -> None:
    try:
        if at_ms is None:
            at_ms = (now() - _PROCESS_START) * 1000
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
            ("seq", seq),
            ("resumed", resumed),
            ("event_type", event_type),
        ):
            if value is not None:
                payload[key] = value
        _LOG.info(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    except BaseException:
        pass


class _Measurement:
    def __init__(self, span: str, fields: dict[str, Any]) -> None:
        self.span, self.fields = span, fields
        self.status: str | None = None
        try:
            self.started = monotonic()
            self.at_ms: float | None = (self.started - _PROCESS_START) * 1000
        except BaseException:
            self.started = None
            self.at_ms = None

    def mark(self, status: str) -> None:
        self.status = status

    def finish(self, exc_type: type[BaseException] | None) -> None:
        try:
            if self.started is None:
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
                duration_ms=(monotonic() - self.started) * 1000,
                status=status,
                at_ms=self.at_ms,
                **self.fields,
            )
        except BaseException:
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


@asynccontextmanager
async def ameasure(span: str, **fields: Any) -> AsyncGenerator[_Measurement]:
    item = _Measurement(span, fields)
    try:
        yield item
    except BaseException as exc:
        item.finish(type(exc))
        raise
    else:
        item.finish(None)


def _tool_failed(name: str, result: Any) -> bool:
    return (
        name in {"search", "read_page", "scrape_page"}
        and isinstance(result, str)
        and result.startswith(_WEB_FAILURE_PREFIXES)
    )


def hooks(
    *,
    actor: str,
    request_id: str | None,
    worker_id: str | None = None,
    parent_id: str | None = None,
):
    """Pydantic AI capability hooks for each model roundtrip and tool execution."""
    from pydantic_ai.capabilities import Hooks

    counts = {"model": 0, "tool": 0}
    errors = {"model": False, "tool": False}
    base = {"request_id": request_id, "worker_id": worker_id, "parent_id": parent_id, "actor": actor}

    async def model_error(ctx, *, request_context, error):
        errors["model"] = True
        raise error

    async def tool_error(ctx, *, call, tool_def, args, error):
        errors["tool"] = True
        raise error

    async def wrap_model_request(ctx, *, request_context, handler):
        try:
            counts["model"] += 1
            seq = counts["model"]
            errors["model"] = False
        except BaseException:
            seq = None
        async with ameasure("model_request", seq=seq, **base) as item:
            try:
                return await handler(request_context)
            except asyncio.CancelledError:
                # Pydantic AI can surface a reported model failure as an internal cancellation.
                if errors["model"]:
                    item.mark("error")
                raise

    async def wrap_tool_execute(ctx, *, call, tool_def, args, handler):
        try:
            counts["tool"] += 1
            seq = counts["tool"]
            tool = call.tool_name
            errors["tool"] = False
        except BaseException:
            seq, tool = None, None
        async with ameasure("tool", tool=tool, seq=seq, **base) as item:
            try:
                result = await handler(args)
            except asyncio.CancelledError:
                if errors["tool"]:
                    item.mark("error")
                raise
            try:
                if tool and _tool_failed(tool, result):
                    item.mark("error")
            except BaseException:
                pass
            return result

    return Hooks(
        model_request=wrap_model_request,
        tool_execute=wrap_tool_execute,
        model_request_error=model_error,
        tool_execute_error=tool_error,
    )
