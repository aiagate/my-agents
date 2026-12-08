"""MCP client: JSON-RPC 2.0 over an HTTP POST endpoint or a stdio subprocess."""

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from my_agents.mcp.events import sse_line_exceeds_limit
from my_agents.result import AppError, Err, Ok, Result

_PROTOCOL_VERSION = "2025-06-18"
_MAX_SSE_EVENT_BYTES = 262_144


@dataclass(frozen=True, slots=True)
class MCPToolInfo:
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)


def _err(code: str, message: str, detail: str = "") -> Err[AppError]:
    return Err(AppError(code, message, detail))


def _parse_response(data: Any) -> Result[dict[str, Any], AppError]:
    if not isinstance(data, dict):
        return _err("mcp_invalid_response", "MCP response is not a JSON object")
    if data.get("jsonrpc") != "2.0":
        return _err("mcp_invalid_response", "MCP response is not JSON-RPC 2.0")
    error = data.get("error")
    if error is not None:
        if not isinstance(error, dict):
            return _err("mcp_invalid_response", "MCP error is not an object")
        message = error.get("message")
        return _err(
            "mcp_rpc_error",
            message if isinstance(message, str) and message else "MCP error response",
            f"code={error.get('code')}",
        )
    result = data.get("result")
    if not isinstance(result, dict):
        return _err("mcp_invalid_response", "MCP response has no result object")
    return Ok(result)


def _parse_sse_frame(
    payload: str, request_id: int
) -> Result[dict[str, Any], AppError] | None:
    try:
        data = json.loads(payload)
    except ValueError as exc:
        return _err("mcp_invalid_response", "MCP SSE data was not JSON", str(exc))
    if not isinstance(data, dict):
        return _err("mcp_invalid_response", "MCP SSE data is not an object")
    if data.get("id") != request_id:
        return None
    return _parse_response(data)


async def _read_sse_rpc_response(
    response: httpx.Response, request_id: int
) -> Result[dict[str, Any], AppError]:
    data_lines: list[str] = []
    event_bytes = 0

    def process_line(raw: bytes) -> Result[dict[str, Any], AppError] | None:
        nonlocal event_bytes
        event_bytes += len(raw) + 1
        if event_bytes > _MAX_SSE_EVENT_BYTES:
            return _err(
                "mcp_event_too_large",
                "MCP SSE event exceeded max_event_bytes",
                f"limit={_MAX_SSE_EVENT_BYTES}",
            )
        line = raw.decode("utf-8", errors="replace").rstrip("\r")
        if line == "":
            if not data_lines:
                event_bytes = 0
                return None
            payload = "\n".join(data_lines)
            data_lines.clear()
            event_bytes = 0
            return _parse_sse_frame(payload, request_id)
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "data":
            data_lines.append(value)
        return None

    buffer = b""
    async for chunk in response.aiter_bytes():
        if sse_line_exceeds_limit(buffer, chunk, _MAX_SSE_EVENT_BYTES):
            return _err(
                "mcp_event_too_large",
                "MCP SSE event exceeded max_event_bytes",
                f"limit={_MAX_SSE_EVENT_BYTES}",
            )
        buffer += chunk
        *lines, buffer = buffer.split(b"\n")
        for raw in lines:
            parsed = process_line(raw)
            if parsed is not None:
                return parsed
    if buffer:
        parsed = process_line(buffer)
        if parsed is not None:
            return parsed
    if data_lines:
        parsed = _parse_sse_frame("\n".join(data_lines), request_id)
        if parsed is not None:
            return parsed
    return _err("mcp_invalid_response", "MCP SSE response had no matching id")


def _parse_tools(result: dict[str, Any]) -> Result[list[MCPToolInfo], AppError]:
    raw_tools = result.get("tools")
    if not isinstance(raw_tools, list):
        return _err("mcp_invalid_response", "MCP tools/list has no tools array")
    tools: list[MCPToolInfo] = []
    for index, raw in enumerate(raw_tools):
        if not isinstance(raw, dict):
            return _err("mcp_invalid_response", f"tools[{index}] is not an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            return _err("mcp_invalid_response", f"tools[{index}].name is missing")
        description = raw.get("description")
        schema = raw.get("inputSchema")
        tools.append(
            MCPToolInfo(
                name=name,
                description=description if isinstance(description, str) else "",
                input_schema=schema if isinstance(schema, dict) else {},
            )
        )
    return Ok(tools)


class MCPClient:
    def __init__(
        self,
        *,
        endpoint_url: str = "",
        command: list[str] | None = None,
        headers: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self._endpoint_url = endpoint_url
        self._command = list(command) if command is not None else None
        self._headers = dict(headers or {})
        self._env = dict(env) if env is not None else None
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._timeout_sec = timeout_sec
        self._session_id: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stdio_lock = asyncio.Lock()
        self._next_id = 0
        self._closed = False

    @classmethod
    def http(
        cls,
        endpoint_url: str,
        *,
        headers: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 30.0,
    ) -> "MCPClient":
        return cls(
            endpoint_url=endpoint_url,
            headers=headers,
            http_client=http_client,
            timeout_sec=timeout_sec,
        )

    @classmethod
    def stdio(
        cls,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_sec: float = 30.0,
    ) -> "MCPClient":
        return cls(command=command, env=env, timeout_sec=timeout_sec)

    async def initialize(
        self, *, client_name: str = "my-agents", client_version: str = "0.1.0"
    ) -> Result[dict[str, Any], AppError]:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
        )
        if isinstance(result, Err):
            return result
        notified = await self._notify("notifications/initialized")
        if isinstance(notified, Err):
            return notified
        return result

    async def list_tools(self) -> Result[list[MCPToolInfo], AppError]:
        result = await self._request("tools/list", {})
        if isinstance(result, Err):
            return result
        return _parse_tools(result.value)

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> Result[dict[str, Any], AppError]:
        if not isinstance(name, str) or not name:
            return _err("mcp_invalid_request", "tool name is required")
        if arguments is not None and not isinstance(arguments, dict):
            return _err("mcp_invalid_request", "tool arguments must be an object")
        return await self._request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )

    async def close(self) -> None:
        self._closed = True
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
        self._http_client = None
        await self._stop_process()

    async def _request(
        self, method: str, params: dict[str, Any]
    ) -> Result[dict[str, Any], AppError]:
        if self._closed:
            return _err("mcp_closed", "MCP client is closed")
        if self._command is not None:
            return await self._request_stdio(method, params)
        return await self._request_http(method, params)

    def _http_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._headers,
        }
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _request_http(
        self, method: str, params: dict[str, Any]
    ) -> Result[dict[str, Any], AppError]:
        client = self._http_client
        if client is None:
            client = httpx.AsyncClient(timeout=self._timeout_sec)
            self._http_client = client
        request_id = self._new_id()
        try:
            async with client.stream(
                "POST",
                self._endpoint_url,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params,
                },
                headers=self._http_headers(),
                timeout=self._timeout_sec,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError:
                    await response.aread()
                    raise
                session_id = response.headers.get("Mcp-Session-Id")
                if session_id:
                    self._session_id = session_id
                content_type = response.headers.get("content-type", "").lower()
                if "text/event-stream" in content_type:
                    # Return as soon as the matching frame arrives; the server
                    # may keep the stream open afterwards.
                    return await _read_sse_rpc_response(response, request_id)
                body = await response.aread()
        except httpx.TimeoutException:
            return _err("mcp_timeout", "MCP request timed out")
        except httpx.HTTPStatusError as exc:
            return _err(
                "mcp_http_error",
                f"MCP endpoint returned HTTP {exc.response.status_code}",
                exc.response.text[:500],
            )
        except httpx.HTTPError as exc:
            return _err("mcp_transport_error", "MCP request failed", str(exc))
        except (httpx.InvalidURL, ValueError) as exc:
            return _err("mcp_invalid_url", "MCP endpoint is not a valid URL", str(exc))
        except RuntimeError as exc:
            return _err("mcp_transport_error", "MCP request failed", str(exc))
        try:
            data = json.loads(body)
        except ValueError as exc:
            return _err("mcp_invalid_json", "MCP response was not JSON", str(exc))
        return _parse_response(data)

    async def _notify(self, method: str) -> Result[None, AppError]:
        if self._command is not None:
            return await self._notify_stdio(method)
        return await self._notify_http(method)

    async def _notify_http(self, method: str) -> Result[None, AppError]:
        client = self._http_client
        if client is None:
            client = httpx.AsyncClient(timeout=self._timeout_sec)
            self._http_client = client
        try:
            response = await client.post(
                self._endpoint_url,
                json={"jsonrpc": "2.0", "method": method},
                headers=self._http_headers(),
                timeout=self._timeout_sec,
            )
        except httpx.TimeoutException:
            return _err("mcp_timeout", "MCP notification timed out")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            return _err("mcp_transport_error", "MCP notification failed", str(exc))
        except RuntimeError as exc:
            return _err("mcp_transport_error", "MCP notification failed", str(exc))
        if not response.is_success:
            return _err(
                "mcp_http_error",
                f"MCP notification returned HTTP {response.status_code}",
            )
        return Ok(None)

    async def _notify_stdio(self, method: str) -> Result[None, AppError]:
        async with self._stdio_lock:
            started = await self._ensure_process()
            if isinstance(started, Err):
                return started
            process = self._process
            assert process is not None
            assert process.stdin is not None
            try:
                line = json.dumps({"jsonrpc": "2.0", "method": method})
                process.stdin.write((line + "\n").encode())
                await process.stdin.drain()
            except (OSError, RuntimeError) as exc:
                return _err(
                    "mcp_process_exit", "MCP stdio process is not writable", str(exc)
                )
            return Ok(None)

    async def _request_stdio(
        self, method: str, params: dict[str, Any]
    ) -> Result[dict[str, Any], AppError]:
        async with self._stdio_lock:
            started = await self._ensure_process()
            if isinstance(started, Err):
                return started
            process = self._process
            assert process is not None
            assert process.stdin is not None
            request_id = self._new_id()
            line = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params,
                }
            )
            try:
                process.stdin.write((line + "\n").encode())
                await process.stdin.drain()
            except (OSError, RuntimeError) as exc:
                return _err(
                    "mcp_process_exit", "MCP stdio process is not writable", str(exc)
                )
            return await self._read_stdio_response(request_id)

    async def _ensure_process(self) -> Result[None, AppError]:
        if self._process is not None:
            return Ok(None)
        if not self._command:
            return _err("mcp_stdio_error", "MCP stdio command is empty")
        env = None
        if self._env is not None:
            env = {**os.environ, **self._env}
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
        except (OSError, ValueError) as exc:
            return _err(
                "mcp_stdio_error", "failed to start MCP stdio process", str(exc)
            )
        return Ok(None)

    async def _read_stdio_response(
        self, request_id: int
    ) -> Result[dict[str, Any], AppError]:
        try:
            return await asyncio.wait_for(
                self._read_stdio_lines(request_id), self._timeout_sec
            )
        except TimeoutError:
            await self._stop_process()
            return _err("mcp_timeout", "MCP stdio response timed out")

    async def _read_stdio_lines(
        self, request_id: int
    ) -> Result[dict[str, Any], AppError]:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        while True:
            line = await process.stdout.readline()
            if not line:
                return _err("mcp_process_exit", "MCP stdio process exited")
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                data = json.loads(text)
            except ValueError as exc:
                return _err(
                    "mcp_invalid_json", "MCP stdio response was not JSON", str(exc)
                )
            if not isinstance(data, dict):
                return _err(
                    "mcp_invalid_response", "MCP stdio response is not an object"
                )
            if data.get("id") != request_id:
                # Server notifications and requests are not part of this client.
                continue
            return _parse_response(data)

    async def _stop_process(self) -> None:
        process = self._process
        self._process = None
        if process is None or process.returncode is not None:
            return
        try:
            process.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=min(self._timeout_sec, 5.0))
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                return
            await process.wait()

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id
