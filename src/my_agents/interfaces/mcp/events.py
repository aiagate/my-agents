"""MCP Events receiver: plain webhooks into the event bus."""

from collections.abc import Awaitable, Callable
from typing import Any

from my_agents.events.models import McpNotificationEvent


def _build_event(source: Any, event_name: Any, summary: Any, data: Any) -> McpNotificationEvent:
    """Assemble an event from loosely-shaped input, filling in defaults."""
    resolved_source = source.strip() if isinstance(source, str) and source.strip() else "mcp"
    resolved_name = event_name.strip() if isinstance(event_name, str) and event_name.strip() else "notification"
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
    def __init__(self, publish: Callable[[McpNotificationEvent], Awaitable[None]]) -> None:
        self._publish = publish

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
        await self._publish(event)
        return event
