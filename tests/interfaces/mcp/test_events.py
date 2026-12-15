"""MCP client and MCP Events receiver tests."""

import asyncio
import sys
from pathlib import Path

import httpx
import pytest
from fastmcp.client.transports import StdioTransport
from models import ScriptedModel, call, reply
from pydantic_ai.mcp import MCPToolset

from my_agents.config import Settings
from my_agents.events import EventBus, McpNotificationEvent
from my_agents.interfaces.mcp import MCPEventsReceiver
from my_agents.main import create_app

pytestmark = pytest.mark.anyio


def _http_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _open_bus(tmp_path: Path) -> EventBus:
    return EventBus(tmp_path / "bus.db")


async def _next_event(bus: EventBus) -> McpNotificationEvent:
    event = await asyncio.wait_for(bus.next_event(), 1.0)
    assert isinstance(event, McpNotificationEvent)
    return event


_STDIO_SERVER = """
from mcp.server import MCPServer
server = MCPServer("echo-server")

@server.tool()
def echo(text: str) -> str:
    return text

server.run()
"""


async def test_stdio_toolset_round_trip(tmp_path: Path) -> None:
    model = ScriptedModel([reply("", [call("mcp", "echo", {"text": "over-stdio"})]), reply("done")])
    tools = MCPToolset(StdioTransport(sys.executable, ["-u", "-c", _STDIO_SERVER]))
    settings = Settings(workspace_path=tmp_path / "ws", obsidian_vault_path=tmp_path / "vault", db_path=tmp_path / "db")
    app = create_app(settings, llm=model, toolsets=(tools,), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(10):
        assert await app.state.session.run_turn("test") == "done"
        assert "over-stdio" in model.calls[-1][-1]["content"]


async def test_webhook_fills_in_defaults(tmp_path: Path) -> None:
    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus.publish)
    try:
        event = await receiver.receive_webhook({"type": "build_done", "message": "built", "payload": {"ok": True}})
        assert (event.source, event.event_name, event.summary) == ("mcp", "build_done", "built")
        assert event.payload == {"ok": True}
        assert await _next_event(bus) == event

        sparse = await receiver.receive_webhook({})
        assert (sparse.source, sparse.event_name, sparse.summary) == ("mcp", "notification", "mcp:notification")
        assert sparse.payload == {}

        with pytest.raises(ValueError):
            await receiver.receive_webhook(["not", "an", "object"])  # ty: ignore[invalid-argument-type]
    finally:
        await bus.close()


async def test_webhook_uses_explicit_source_and_scalar_data(tmp_path: Path) -> None:
    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus.publish)
    try:
        event = await receiver.receive_webhook(
            {"source": " github ", "event": "push", "summary": "  pushed  ", "data": "raw"}
        )
        assert (event.source, event.event_name, event.summary) == ("github", "push", "pushed")
        assert event.payload == {"data": "raw"}
        await _next_event(bus)
    finally:
        await bus.close()


async def test_sse_subscription_respects_max_events(tmp_path: Path) -> None:
    stream = 'event: update\ndata: {"summary":"one","data":{"n":1}}\n\nevent: update\ndata: {"summary":"two"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept"] == "text/event-stream"
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus.publish)
    async with _http_client(handler) as http:
        try:
            count = await receiver.consume_sse_stream(
                "https://mcp.test/sse", source="mcp", http_client=http, max_events=1
            )
            assert count == 1
            first = await _next_event(bus)
            assert (first.event_name, first.summary, first.payload) == ("update", "one", {"n": 1})
        finally:
            await bus.close()


async def test_sse_subscription_publishes_all_events(tmp_path: Path) -> None:
    stream = 'event: ping\ndata: {"summary":"one"}\n\nevent: ping\ndata: {"summary":"two"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus.publish)
    async with _http_client(handler) as http:
        try:
            count = await receiver.consume_sse_stream("https://mcp.test/sse", source="feed", http_client=http)
            assert count == 2
            events = [await _next_event(bus), await _next_event(bus)]
            assert [event.summary for event in events] == ["one", "two"]
            assert all(event.event_name == "ping" and event.source == "feed" for event in events)
        finally:
            await bus.close()
