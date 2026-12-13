"""MCP client and MCP Events receiver tests."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_agents.bus import EventBus, McpNotificationEvent
from my_agents.mcp import (
    MCPClient,
    MCPEventsReceiver,
    MCPToolInfo,
    to_openai_tools,
)

pytestmark = pytest.mark.anyio


def _rpc(request: httpx.Request, result: dict[str, Any]) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


def _http_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _open_bus(tmp_path: Path) -> EventBus:
    return EventBus(tmp_path / "bus.db")


async def _next_event(bus: EventBus) -> McpNotificationEvent:
    event = await asyncio.wait_for(bus.next_event(), 1.0)
    assert isinstance(event, McpNotificationEvent)
    return event


async def test_http_client_round_trip() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "test-key"
        body = json.loads(request.content)
        seen.append(body)
        if "id" not in body:
            return httpx.Response(202)
        method = body["method"]
        if method == "initialize":
            return _rpc(request, {"protocolVersion": "2024-11-05", "serverInfo": {"name": "s"}})
        if method == "tools/list":
            return _rpc(
                request,
                {"tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]},
            )
        return _rpc(request, {"content": [{"type": "text", "text": "pong"}]})

    async with _http_client(handler) as http:
        client = MCPClient.http(
            "https://mcp.test/rpc", headers={"X-Api-Key": "test-key"}, http_client=http
        )
        initialized = await client.initialize(protocol_version="2024-11-05")
        assert initialized["serverInfo"]["name"] == "s"
        assert (await client.list_tools())[0].name == "echo"
        called = await client.call_tool("echo", {"text": "hi"})
        assert called["content"][0]["text"] == "pong"
        await client.call_tool("echo")
        await client.close()
        assert not http.is_closed

    assert [body["method"] for body in seen] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
        "tools/call",
    ]
    assert seen[0]["params"]["protocolVersion"] == "2024-11-05"
    assert seen[1] == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert seen[3]["params"] == {"name": "echo", "arguments": {"text": "hi"}}
    assert seen[4]["params"] == {"name": "echo", "arguments": {}}


async def test_http_client_tracks_session_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if request.headers.get("Mcp-Session-Id") is None:
            response = _rpc(request, {"serverInfo": {"name": "s"}})
            response.headers["Mcp-Session-Id"] = "abc123"
            return response
        return _rpc(request, {"tools": []})

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        await client.initialize()
        assert (await client.list_tools()) == []
        await client.close()


async def test_list_tools_skips_malformed_entries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc(
            request,
            {
                "tools": [
                    "not-an-object",
                    {"description": "missing name"},
                    {"name": ""},
                    {"name": 42},
                    {"name": "ok", "description": 7, "inputSchema": "nope"},
                    {"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}},
                ]
            },
        )

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        tools = await client.list_tools()
        await client.close()

    assert tools == [
        MCPToolInfo(name="ok"),
        MCPToolInfo(name="echo", description="Echo", input_schema={"type": "object"}),
    ]
    assert to_openai_tools(tools)[0] == {
        "type": "function",
        "function": {
            "name": "ok",
            "description": "",
            "parameters": {"type": "object", "properties": {}},
        },
    }


async def test_rpc_error_body_is_preserved() -> None:
    long_message = "x" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": long_message}},
        )

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        with pytest.raises(RuntimeError) as excinfo:
            await client.initialize()
        await client.close()

    assert long_message in str(excinfo.value)
    assert "-32000" in str(excinfo.value)


async def test_http_error_body_is_preserved() -> None:
    body = "boom " * 2000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=body)

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        with pytest.raises(RuntimeError) as excinfo:
            await client.call_tool("echo")
        await client.close()

    assert body.strip() in str(excinfo.value)
    assert "500" in str(excinfo.value)


async def test_call_tool_validates_arguments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc(request, {})

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        with pytest.raises(ValueError):
            await client.call_tool("")
        with pytest.raises(ValueError):
            await client.call_tool("echo", ["not", "an", "object"])  # ty: ignore[invalid-argument-type]
        await client.close()


async def test_http_sse_response_is_read() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        text = (
            ": keepalive\n\n"
            'event: message\n'
            f'data: {{"jsonrpc":"2.0","id":{body["id"]},"result":{{"tools":[]}}}}\n\n'
        )
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    async with _http_client(handler) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        assert (await client.list_tools()) == []
        await client.close()


_STDIO_SERVER = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "serverInfo": {"name": "stdio"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo"}]}
    else:
        result = {"content": [{"type": "text", "text": request["params"]["arguments"].get("text", "")}]}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


async def test_stdio_client_round_trip() -> None:
    client = MCPClient.stdio([sys.executable, "-u", "-c", _STDIO_SERVER], timeout_sec=10.0)
    try:
        initialized = await client.initialize()
        assert initialized["serverInfo"]["name"] == "stdio"
        tools = await client.list_tools()
        assert tools[0].name == "echo"
        result = await client.call_tool("echo", {"text": "over-stdio"})
        assert result["content"][0]["text"] == "over-stdio"
    finally:
        await client.close()


async def test_webhook_fills_in_defaults(tmp_path: Path) -> None:
    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus)
    try:
        event = await receiver.receive_webhook(
            {"type": "build_done", "message": "built", "payload": {"ok": True}}
        )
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
    receiver = MCPEventsReceiver(bus)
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
    stream = (
        'event: update\ndata: {"summary":"one","data":{"n":1}}\n\n'
        'event: update\ndata: {"summary":"two"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept"] == "text/event-stream"
        return httpx.Response(
            200, text=stream, headers={"content-type": "text/event-stream"}
        )

    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus)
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
        return httpx.Response(
            200, text=stream, headers={"content-type": "text/event-stream"}
        )

    bus = await _open_bus(tmp_path)
    receiver = MCPEventsReceiver(bus)
    async with _http_client(handler) as http:
        try:
            count = await receiver.consume_sse_stream(
                "https://mcp.test/sse", source="feed", http_client=http
            )
            assert count == 2
            events = [await _next_event(bus), await _next_event(bus)]
            assert [event.summary for event in events] == ["one", "two"]
            assert all(event.event_name == "ping" and event.source == "feed" for event in events)
        finally:
            await bus.close()
