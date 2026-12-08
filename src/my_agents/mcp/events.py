"""MCP Events receiver: signed webhooks and SSE streams into the event bus."""

import asyncio
import hashlib
import hmac
import json
from typing import Any

import httpx

from my_agents.bus import EventBus, McpNotificationEvent
from my_agents.result import AppError, Err, Ok, Result


def _err(code: str, message: str, detail: str = "") -> Err[AppError]:
    return Err(AppError(code, message, detail))


def _build_event(
    source: Any, event_name: Any, summary: Any, data: Any
) -> Result[McpNotificationEvent, AppError]:
    for value in (source, event_name, summary):
        if not isinstance(value, str) or not value.strip():
            return _err(
                "invalid_mcp_event",
                "source, event_name and summary must be non-empty strings",
            )
    if not isinstance(data, dict):
        return _err("invalid_mcp_event", "data must be an object")
    return Ok(
        McpNotificationEvent(
            source=source,
            event_name=event_name,
            summary=summary,
            payload=data,
        )
    )


def sse_line_exceeds_limit(pending_line: bytes, chunk: bytes, max_bytes: int) -> bool:
    """Check line lengths in ``chunk`` before joining it onto ``pending_line``.

    A chunk may hold several small events; only a single oversized line is a
    rejection, so the check walks newline boundaries instead of summing bytes.
    """
    cursor = 0
    carried = len(pending_line)
    while True:
        newline = chunk.find(b"\n", cursor)
        if newline < 0:
            return carried + len(chunk) - cursor > max_bytes
        if carried + newline - cursor > max_bytes:
            return True
        cursor = newline + 1
        carried = 0


def _signature_matches(
    secret: str, raw_body: bytes | None, signature: str | None
) -> bool:
    if raw_body is None or not signature:
        return False
    provided = signature.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:]
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided.lower())


class MCPEventsReceiver:
    def __init__(self, bus: EventBus, *, webhook_secret: str = "") -> None:
        self._bus = bus
        self._webhook_secret = webhook_secret

    async def receive_webhook(
        self,
        payload: dict[str, Any],
        *,
        raw_body: bytes | None = None,
        signature: str | None = None,
    ) -> Result[McpNotificationEvent, AppError]:
        if self._webhook_secret and not _signature_matches(
            self._webhook_secret, raw_body, signature
        ):
            return _err(
                "invalid_signature", "MCP webhook signature is missing or invalid"
            )
        if not isinstance(payload, dict):
            return _err("invalid_mcp_event", "MCP webhook payload must be an object")
        data = payload["data"] if "data" in payload else {}
        event = _build_event(
            payload.get("source"),
            payload.get("event_name"),
            payload.get("summary"),
            data,
        )
        if isinstance(event, Err):
            return event
        published = await self._bus.publish(event.value)
        if isinstance(published, Err):
            return published
        return Ok(event.value)

    async def consume_sse_stream(
        self,
        url: str,
        *,
        source: str,
        headers: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_events: int | None = None,
        max_event_bytes: int = 262_144,
    ) -> Result[int, AppError]:
        if max_events is not None and max_events <= 0:
            return Ok(0)
        client = http_client or httpx.AsyncClient(timeout=None)
        count = 0
        event_name = ""
        data_lines: list[str] = []
        event_bytes = 0

        async def handle_line(raw: bytes) -> Result[bool, AppError]:
            nonlocal event_name, data_lines, event_bytes
            event_bytes += len(raw) + 1
            if event_bytes > max_event_bytes:
                return _err(
                    "mcp_event_too_large",
                    "MCP SSE event exceeded max_event_bytes",
                    f"limit={max_event_bytes}",
                )
            line = raw.decode("utf-8", errors="replace").rstrip("\r")
            if line == "":
                if not data_lines:
                    event_name = ""
                    event_bytes = 0
                    return Ok(False)
                published = await self._publish_sse_event(
                    source, event_name, "\n".join(data_lines)
                )
                event_name = ""
                data_lines = []
                event_bytes = 0
                if isinstance(published, Err):
                    return published
                return Ok(True)
            if line.startswith(":"):
                return Ok(False)
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                event_name = value
            elif field == "data":
                data_lines.append(value)
            return Ok(False)

        try:
            request_headers = {
                "Accept": "text/event-stream",
                **(headers or {}),
            }
            async with client.stream("GET", url, headers=request_headers) as response:
                response.raise_for_status()
                buffer = b""
                async for chunk in response.aiter_bytes():
                    # aiter_lines() would buffer an endless line; reject before joining.
                    if sse_line_exceeds_limit(buffer, chunk, max_event_bytes):
                        return _err(
                            "mcp_event_too_large",
                            "MCP SSE event exceeded max_event_bytes",
                            f"limit={max_event_bytes}",
                        )
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\n")
                    for raw in lines:
                        handled = await handle_line(raw)
                        if isinstance(handled, Err):
                            return handled
                        if handled.value:
                            count += 1
                            if max_events is not None and count >= max_events:
                                return Ok(count)
                if buffer:
                    handled = await handle_line(buffer)
                    if isinstance(handled, Err):
                        return handled
                    if handled.value:
                        count += 1
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            return _err("mcp_stream_error", "MCP SSE stream timed out")
        except httpx.HTTPStatusError as exc:
            return _err(
                "mcp_stream_error",
                f"MCP SSE stream returned HTTP {exc.response.status_code}",
            )
        except httpx.HTTPError as exc:
            return _err("mcp_stream_error", "MCP SSE stream failed", str(exc))
        except (httpx.InvalidURL, ValueError, httpx.StreamError) as exc:
            return _err("mcp_stream_error", "MCP SSE stream failed", str(exc))
        finally:
            if http_client is None:
                await client.aclose()
        return Ok(count)

    async def _publish_sse_event(
        self, source: str, sse_event: str, raw_data: str
    ) -> Result[McpNotificationEvent, AppError]:
        try:
            data = json.loads(raw_data)
        except ValueError as exc:
            return _err("mcp_stream_error", "MCP SSE data was not JSON", str(exc))
        if not isinstance(data, dict):
            return _err("mcp_stream_error", "MCP SSE data is not an object")
        payload = data.get("data", {})
        event_name = data.get("event_name")
        if not isinstance(event_name, str) or not event_name.strip():
            event_name = sse_event
        event = _build_event(source, event_name, data.get("summary"), payload)
        if isinstance(event, Err):
            return _err(
                "mcp_stream_error",
                "invalid MCP event in SSE stream",
                event.error.message,
            )
        published = await self._bus.publish(event.value)
        if isinstance(published, Err):
            return published
        return Ok(event.value)
