import asyncio
import hashlib
import hmac
import json
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_agents.bus import Event, EventBus, McpNotificationEvent
from my_agents.mcp import MCPClient, MCPEventsReceiver, MCPToolInfo
from my_agents.result import Err, Ok

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def _open_bus(tmp_path: Path) -> AsyncGenerator[EventBus]:
    bus = EventBus(tmp_path / "bus.db")
    try:
        yield bus
    finally:
        await bus.close()


async def _next_event(bus: EventBus) -> Event:
    return await asyncio.wait_for(bus.next_event(), 1.0)


def _rpc_result(request: httpx.Request, result: dict[str, Any]) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200, json={"jsonrpc": "2.0", "id": body["id"], "result": result}
    )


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
            return _rpc_result(
                request,
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "serverInfo": {"name": "test-server", "version": "1.0"},
                },
            )
        if method == "tools/list":
            return _rpc_result(
                request,
                {
                    "tools": [
                        {
                            "name": "echo",
                            "description": "Echo text",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                            },
                        }
                    ]
                },
            )
        return _rpc_result(request, {"content": [{"type": "text", "text": "echoed"}]})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = MCPClient.http(
            "https://mcp.test/rpc",
            headers={"X-Api-Key": "test-key"},
            http_client=http,
        )
        initialized = await client.initialize()
        assert isinstance(initialized, Ok)
        assert initialized.value["serverInfo"]["name"] == "test-server"

        listed = await client.list_tools()
        assert isinstance(listed, Ok)
        assert listed.value == [
            MCPToolInfo(
                name="echo",
                description="Echo text",
                input_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            )
        ]

        called = await client.call_tool("echo", {"text": "hello"})
        assert isinstance(called, Ok)
        assert called.value["content"][0]["text"] == "echoed"

        called_default = await client.call_tool("echo")
        assert isinstance(called_default, Ok)

        await client.close()
        assert not http.is_closed

    assert [body["method"] for body in seen] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
        "tools/call",
    ]
    assert [body.get("id") for body in seen] == [1, None, 2, 3, 4]
    assert seen[0]["jsonrpc"] == "2.0"
    assert seen[1] == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert seen[0]["params"]["clientInfo"] == {
        "name": "my-agents",
        "version": "0.1.0",
    }
    assert seen[3]["params"] == {"name": "echo", "arguments": {"text": "hello"}}
    assert seen[4]["params"] == {"name": "echo", "arguments": {}}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("rpc_error", "mcp_rpc_error"),
        ("http_500", "mcp_http_error"),
        ("invalid_json", "mcp_invalid_json"),
        ("invalid_result", "mcp_invalid_response"),
        ("timeout", "mcp_timeout"),
        ("sse_no_match", "mcp_invalid_response"),
        ("sse_bad_json", "mcp_invalid_response"),
    ],
)
async def test_http_client_returns_err(mode: str, expected: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "rpc_error":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {"code": -32601, "message": "no such method"},
                },
            )
        if mode == "http_500":
            return httpx.Response(500, text="boom")
        if mode == "invalid_json":
            return httpx.Response(200, text="not json")
        if mode == "invalid_result":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": []})
        if mode == "sse_no_match":
            body = 'data: {"jsonrpc":"2.0","id":99,"result":{}}\n\n'
            return httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        if mode == "sse_bad_json":
            return httpx.Response(
                200,
                text="data: {oops}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        result = await client.initialize()
        await client.close()

    assert isinstance(result, Err)
    assert result.error.code == expected


async def test_http_initialize_fails_when_notification_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(500, text="nope")
        return _rpc_result(
            request,
            {"protocolVersion": "2025-06-18", "serverInfo": {"name": "s"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        result = await client.initialize()
        await client.close()

    assert isinstance(result, Err)
    assert result.error.code == "mcp_http_error"


_SSE_RPC_BODY = (
    "event: message\n"
    'data: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n'
    "\n"
    'data: {"jsonrpc":"2.0",\n'
    'data: "id":2,"result":{"tools":[]}}\n'
    "\n"
)


async def test_http_client_parses_sse_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(204)
        if body["method"] == "initialize":
            return _rpc_result(
                request,
                {"protocolVersion": "2025-06-18", "serverInfo": {"name": "sse"}},
            )
        return httpx.Response(
            200, text=_SSE_RPC_BODY, headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        initialized = await client.initialize()
        assert isinstance(initialized, Ok)
        listed = await client.list_tools()
        await client.close()

    assert isinstance(listed, Ok)
    assert listed.value == []


_STDIO_SERVER = """
import json
import sys

log_path = sys.argv[1] if len(sys.argv) > 1 else ""

for line in sys.stdin:
    if log_path:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(line)
    message = json.loads(line)
    request_id = message.get("id")
    if request_id is None:
        continue
    method = message.get("method")
    if method == "initialize":
        result = {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "serverInfo": {"name": "stdio-server", "version": "1.0"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "echo",
                    "description": "Echo",
                    "inputSchema": {"type": "object"},
                }
            ]
        }
    elif method == "tools/call":
        arguments = message.get("params", {}).get("arguments", {})
        result = {
            "content": [{"type": "text", "text": json.dumps(arguments)}]
        }
    else:
        result = {}
    print(
        json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}),
        flush=True,
    )
"""


def _write_script(tmp_path: Path, source: str) -> Path:
    script = tmp_path / "server.py"
    script.write_text(source, encoding="utf-8")
    return script


async def test_stdio_client_round_trip(tmp_path: Path) -> None:
    script = _write_script(tmp_path, _STDIO_SERVER)
    log = tmp_path / "requests.jsonl"
    client = MCPClient.stdio(
        [sys.executable, "-u", str(script), str(log)], timeout_sec=5.0
    )
    try:
        initialized = await client.initialize()
        assert isinstance(initialized, Ok)
        assert initialized.value["serverInfo"]["name"] == "stdio-server"

        listed = await client.list_tools()
        assert isinstance(listed, Ok)
        assert [tool.name for tool in listed.value] == ["echo"]

        called = await client.call_tool("echo", {"value": 7})
        assert isinstance(called, Ok)
        text = called.value["content"][0]["text"]
        assert json.loads(text) == {"value": 7}
    finally:
        await client.close()
    await client.close()

    sent = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert {"jsonrpc": "2.0", "method": "notifications/initialized"} in sent


async def test_stdio_client_reports_process_exit(tmp_path: Path) -> None:
    script = _write_script(tmp_path, "import sys\nsys.exit(3)\n")
    client = MCPClient.stdio([sys.executable, "-u", str(script)], timeout_sec=2.0)
    try:
        result = await client.initialize()
    finally:
        await client.close()

    assert isinstance(result, Err)
    assert result.error.code == "mcp_process_exit"


async def test_stdio_client_reports_timeout(tmp_path: Path) -> None:
    script = _write_script(tmp_path, "import time\ntime.sleep(30)\n")
    client = MCPClient.stdio([sys.executable, "-u", str(script)], timeout_sec=0.2)
    try:
        result = await client.initialize()
    finally:
        await client.close()

    assert isinstance(result, Err)
    assert result.error.code == "mcp_timeout"


async def test_receive_webhook_publishes_event(tmp_path: Path) -> None:
    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus)
        result = await receiver.receive_webhook(
            {
                "source": "calendar",
                "event_name": "event_created",
                "summary": "New meeting",
                "data": {"id": "abc"},
            }
        )
        assert isinstance(result, Ok)
        event = result.value
        assert isinstance(event, McpNotificationEvent)
        assert event.source == "calendar"
        assert event.event_name == "event_created"
        assert event.payload == {"id": "abc"}

        queued = await _next_event(bus)
        assert queued == event


async def test_receive_webhook_verifies_hmac(tmp_path: Path) -> None:
    secret = "whsec_test"
    payload: dict[str, Any] = {
        "source": "ci",
        "event_name": "build_failed",
        "summary": "Build failed",
        "data": {"run": 1},
    }
    raw = json.dumps(payload).encode()
    digest = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()

    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus, webhook_secret=secret)
        for signature in (f"sha256={digest}", digest):
            result = await receiver.receive_webhook(
                payload, raw_body=raw, signature=signature
            )
            assert isinstance(result, Ok)

        wrong = await receiver.receive_webhook(
            payload, raw_body=raw, signature="sha256=deadbeef"
        )
        assert isinstance(wrong, Err)
        assert wrong.error.code == "invalid_signature"

        missing = await receiver.receive_webhook(payload, raw_body=raw)
        assert isinstance(missing, Err)
        assert missing.error.code == "invalid_signature"

        no_body = await receiver.receive_webhook(payload, signature=f"sha256={digest}")
        assert isinstance(no_body, Err)
        assert no_body.error.code == "invalid_signature"

        invalid_event = await receiver.receive_webhook(
            {"source": "ci"}, raw_body=raw, signature=f"sha256={digest}"
        )
        assert isinstance(invalid_event, Err)
        assert invalid_event.error.code == "invalid_mcp_event"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"source": "s", "event_name": "e"},
        {"source": "", "event_name": "e", "summary": "s"},
        {"source": "s", "event_name": " ", "summary": "s"},
        {"source": "s", "event_name": "e", "summary": 1},
        {"source": "s", "event_name": "e", "summary": "s", "data": []},
        {"source": True, "event_name": "e", "summary": "s"},
    ],
)
async def test_receive_webhook_rejects_invalid_payload(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    async with _open_bus(tmp_path) as bus:
        result = await MCPEventsReceiver(bus).receive_webhook(payload)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_mcp_event"


_SSE_BODY = (
    "event: fallback\n"
    'data: {"summary":"from event field"}\n'
    "\n"
    ": keepalive\n"
    'data: {"event_name":"build.done","summary":"built","data":{"n":1}}\n'
    "\n"
    'data: {"event_name":"multi",\n'
    'data: "summary":"joined"}\n'
    "\n"
)


def _sse_handler(request: httpx.Request) -> httpx.Response:
    assert request.method == "GET"
    assert request.headers["accept"] == "text/event-stream"
    return httpx.Response(
        200, text=_SSE_BODY, headers={"content-type": "text/event-stream"}
    )


async def test_consume_sse_stream_publishes_events(tmp_path: Path) -> None:
    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_sse_handler)
        ) as http:
            result = await receiver.consume_sse_stream(
                "https://mcp.test/events", source="ci", http_client=http
            )

        assert isinstance(result, Ok)
        assert result.value == 3

        first, second, third = [await _next_event(bus) for _ in range(3)]
        assert isinstance(first, McpNotificationEvent)
        assert first.source == "ci"
        assert first.event_name == "fallback"
        assert first.summary == "from event field"
        assert first.payload == {}

        assert isinstance(second, McpNotificationEvent)
        assert second.event_name == "build.done"
        assert second.payload == {"n": 1}

        assert isinstance(third, McpNotificationEvent)
        assert third.event_name == "multi"
        assert third.summary == "joined"


async def test_consume_sse_stream_stops_at_max_events(tmp_path: Path) -> None:
    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_sse_handler)
        ) as http:
            result = await receiver.consume_sse_stream(
                "https://mcp.test/events",
                source="ci",
                http_client=http,
                max_events=1,
            )

        assert isinstance(result, Ok)
        assert result.value == 1
        event = await _next_event(bus)
        assert isinstance(event, McpNotificationEvent)
        assert event.event_name == "fallback"


class _HangingByteStream(httpx.AsyncByteStream):
    def __init__(self, chunk: bytes) -> None:
        self._chunk = chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._chunk
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        return None


async def test_consume_sse_stream_cancels_cleanly(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_HangingByteStream(
                b'data: {"event_name":"ping","summary":"pong"}\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            task = asyncio.create_task(
                receiver.consume_sse_stream(
                    "https://mcp.test/events", source="ci", http_client=http
                )
            )
            event = await _next_event(bus)
            assert isinstance(event, McpNotificationEvent)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.parametrize(
    "mode", ["http_500", "connect_error", "bad_json", "invalid_event"]
)
async def test_consume_sse_stream_returns_err(tmp_path: Path, mode: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "connect_error":
            raise httpx.ConnectError("no route", request=request)
        if mode == "http_500":
            return httpx.Response(500, text="boom")
        body = (
            "data: {oops}\n\n" if mode == "bad_json" else 'data: {"event_name":"x"}\n\n'
        )
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    async with _open_bus(tmp_path) as bus:
        receiver = MCPEventsReceiver(bus)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            result = await receiver.consume_sse_stream(
                "https://mcp.test/events", source="ci", http_client=http
            )

    assert isinstance(result, Err)
    assert result.error.code == "mcp_stream_error"


@pytest.mark.parametrize(
    "body",
    [
        b"x" * 4096,
        b"data: " + b"y" * 4096 + b"\n\n",
        b'data: {"summary":"s"}\n' * 256 + b"\n",
    ],
)
async def test_consume_sse_stream_cuts_oversized_event(
    tmp_path: Path, body: bytes
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_HangingByteStream(body),
            headers={"content-type": "text/event-stream"},
        )

    async with _open_bus(tmp_path) as bus:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            result = await asyncio.wait_for(
                MCPEventsReceiver(bus).consume_sse_stream(
                    "https://mcp.test/events",
                    source="ci",
                    http_client=http,
                    max_event_bytes=1024,
                ),
                2.0,
            )

    assert isinstance(result, Err)
    assert result.error.code == "mcp_event_too_large"


async def test_consume_sse_stream_rejects_oversized_single_chunk(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_HangingByteStream(b"data: " + b"y" * 4096),
            headers={"content-type": "text/event-stream"},
        )

    async with _open_bus(tmp_path) as bus:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            result = await asyncio.wait_for(
                MCPEventsReceiver(bus).consume_sse_stream(
                    "https://mcp.test/events",
                    source="ci",
                    http_client=http,
                    max_event_bytes=1024,
                ),
                2.0,
            )

    assert isinstance(result, Err)
    assert result.error.code == "mcp_event_too_large"


async def test_consume_sse_stream_accepts_many_small_events_in_one_chunk(
    tmp_path: Path,
) -> None:
    body = b'data: {"event_name":"e","summary":"s"}\n\n' * 4
    assert len(body) > 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    async with _open_bus(tmp_path) as bus:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            result = await MCPEventsReceiver(bus).consume_sse_stream(
                "https://mcp.test/events",
                source="ci",
                http_client=http,
                max_event_bytes=64,
            )

    assert isinstance(result, Ok)
    assert result.value == 4


async def test_http_client_returns_on_matching_sse_frame_while_stream_open() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            return _rpc_result(
                request,
                {"protocolVersion": "2025-06-18", "serverInfo": {"name": "sse"}},
            )
        frame = (
            f'data: {{"jsonrpc":"2.0","id":{body["id"]},"result":{{"tools":[]}}}}\n\n'
        )
        return httpx.Response(
            200,
            stream=_HangingByteStream(frame.encode()),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = MCPClient.http("https://mcp.test/rpc", http_client=http)
        try:
            listed = await asyncio.wait_for(client.list_tools(), 2)
        finally:
            await client.close()

    assert isinstance(listed, Ok)
    assert listed.value == []
