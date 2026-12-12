"""MCP Events receiver: plain webhooks and SSE streams into the event bus."""

import asyncio
import json
from typing import Any

import httpx

from my_agents.bus import EventBus, McpNotificationEvent


def _build_event(
    source: Any, event_name: Any, summary: Any, data: Any
) -> McpNotificationEvent:
    """Assemble an event from loosely-shaped input, filling in defaults."""
    resolved_source = (
        source.strip() if isinstance(source, str) and source.strip() else "mcp"
    )
    resolved_name = (
        event_name.strip()
        if isinstance(event_name, str) and event_name.strip()
        else "notification"
    )
    if isinstance(summary, str) and summary.strip():
        resolved_summary = summary.strip()
    else:
        resolved_summary = f"{resolved_source}:{resolved_name}"
    if isinstance(data, dict):
        payload = data
    elif data is None:
        payload = {}
    else:
        payload = {"data": data}
    return McpNotificationEvent(
        source=resolved_source,
        event_name=resolved_name,
        summary=resolved_summary,
        payload=payload,
    )


class MCPEventsReceiver:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    async def receive_webhook(self, payload: dict[str, Any]) -> McpNotificationEvent:
        """Turn a webhook JSON body into an event and publish it."""
        if not isinstance(payload, dict):
            raise ValueError("MCP webhook payload must be an object")
        data = payload.get("data", payload.get("payload", {}))
        event = _build_event(
            payload.get("source"),
            payload.get("event_name", payload.get("event", payload.get("type"))),
            payload.get("summary", payload.get("message")),
            data,
        )
        await self._bus.publish(event)
        return event

    async def consume_sse_stream(
        self,
        url: str,
        *,
        source: str,
        headers: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float | None = None,
        max_events: int | None = None,
    ) -> int:
        """Subscribe to an SSE stream and publish each event; returns the count."""
        if max_events is not None and max_events <= 0:
            return 0
        client = http_client or httpx.AsyncClient(timeout=timeout_sec)
        count = 0
        event_name = ""
        data_lines: list[str] = []

        async def handle_line(line: str) -> bool:
            nonlocal event_name, data_lines
            line = line.rstrip("\r")
            if line == "":
                if not data_lines:
                    event_name = ""
                    return False
                await self._publish_sse_event(
                    source, event_name, "\n".join(data_lines)
                )
                event_name = ""
                data_lines = []
                return True
            if line.startswith(":"):
                return False
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                event_name = value
            elif field == "data":
                data_lines.append(value)
            return False

        try:
            request_headers = {"Accept": "text/event-stream", **(headers or {})}
            async with client.stream("GET", url, headers=request_headers) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise RuntimeError(
                        f"MCP SSE stream returned HTTP {response.status_code}: "
                        f"{body.decode('utf-8', 'replace')}"
                    )
                async for line in response.aiter_lines():
                    if await handle_line(line):
                        count += 1
                        if max_events is not None and count >= max_events:
                            return count
            if data_lines:
                await self._publish_sse_event(source, event_name, "\n".join(data_lines))
                count += 1
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"MCP SSE stream timed out: {url}") from exc
        except httpx.InvalidURL as exc:
            raise ValueError(f"MCP SSE URL is not valid: {url}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"MCP SSE stream failed ({url}): {exc}") from exc
        finally:
            if http_client is None:
                await client.aclose()
        return count

    async def _publish_sse_event(
        self, source: str, sse_event: str, raw_data: str
    ) -> McpNotificationEvent:
        try:
            data = json.loads(raw_data)
        except ValueError as exc:
            raise ValueError(f"MCP SSE data was not JSON: {raw_data}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"MCP SSE data is not an object: {raw_data}")
        event = _build_event(
            data.get("source", source),
            data.get("event_name", sse_event),
            data.get("summary"),
            data.get("data", data.get("payload", {})),
        )
        await self._bus.publish(event)
        return event
