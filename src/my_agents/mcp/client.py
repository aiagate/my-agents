"""MCP client: JSON-RPC 2.0 over an HTTP POST endpoint or a stdio subprocess."""

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_PROTOCOL_VERSION = "2025-06-18"

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MCPToolInfo:
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert to an OpenAI ``tools`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema
                or {"type": "object", "properties": {}},
            },
        }


def to_openai_tools(tools: list[MCPToolInfo]) -> list[dict[str, Any]]:
    return [tool.to_openai_tool() for tool in tools]


def _parse_response(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("MCP response is not a JSON object")
    if data.get("jsonrpc") != "2.0":
        raise ValueError("MCP response is not JSON-RPC 2.0")
    error = data.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise ValueError("MCP error is not an object")
        message = error.get("message")
        raise RuntimeError(
            f"MCP error response (code={error.get('code')}): {message or data}"
        )
    result = data.get("result")
    if not isinstance(result, dict):
        raise ValueError("MCP response has no result object")
    return result


def _parse_sse_frame(payload: str, request_id: int) -> dict[str, Any] | None:
    try:
        data = json.loads(payload)
    except ValueError as exc:
        raise ValueError(f"MCP SSE data was not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("MCP SSE data is not an object")
    if data.get("id") != request_id:
        return None
    return _parse_response(data)


async def _read_sse_rpc_response(
    response: httpx.Response, request_id: int
) -> dict[str, Any]:
    """Read the SSE stream until the frame matching ``request_id`` shows up."""
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        line = line.rstrip("\r")
        if line == "":
            if not data_lines:
                continue
            payload = "\n".join(data_lines)
            data_lines.clear()
            parsed = _parse_sse_frame(payload, request_id)
            if parsed is not None:
                return parsed
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "data":
            data_lines.append(value)
    if data_lines:
        parsed = _parse_sse_frame("\n".join(data_lines), request_id)
        if parsed is not None:
            return parsed
    raise RuntimeError("MCP SSE response had no matching id")


def _parse_tools(result: dict[str, Any]) -> list[MCPToolInfo]:
    """Leniently collect well-formed tools; malformed entries are skipped."""
    raw_tools = result.get("tools")
    if not isinstance(raw_tools, list):
        raise ValueError("MCP tools/list has no tools array")
    tools: list[MCPToolInfo] = []
    for index, raw in enumerate(raw_tools):
        if not isinstance(raw, dict):
            _LOG.warning("MCP tools[%d] is not an object; skipped", index)
            continue
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            _LOG.warning("MCP tools[%d] has no name; skipped", index)
            continue
        description = raw.get("description")
        schema = raw.get("inputSchema")
        tools.append(
            MCPToolInfo(
                name=name,
                description=description if isinstance(description, str) else "",
                input_schema=schema if isinstance(schema, dict) else {},
            )
        )
    return tools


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
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    ) -> None:
        self._endpoint_url = endpoint_url
        self._command = list(command) if command is not None else None
        self._headers = dict(headers or {})
        self._env = dict(env) if env is not None else None
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._timeout_sec = timeout_sec
        self._protocol_version = protocol_version
        self._session_id: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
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
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    ) -> "MCPClient":
        return cls(
            endpoint_url=endpoint_url,
            headers=headers,
            http_client=http_client,
            timeout_sec=timeout_sec,
            protocol_version=protocol_version,
        )

    @classmethod
    def stdio(
        cls,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_sec: float = 30.0,
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    ) -> "MCPClient":
        return cls(
            command=command,
            env=env,
            timeout_sec=timeout_sec,
            protocol_version=protocol_version,
        )

    async def initialize(
        self,
        *,
        client_name: str = "my-agents",
        client_version: str = "0.1.0",
        protocol_version: str | None = None,
    ) -> dict[str, Any]:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": protocol_version or self._protocol_version,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
        )
        await self._notify("notifications/initialized")
        return result

    async def list_tools(self) -> list[MCPToolInfo]:
        return _parse_tools(await self._request("tools/list", {}))

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name:
            raise ValueError("tool name is required")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        return await self._request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )

    async def close(self) -> None:
        self._closed = True
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
        self._http_client = None
        await self._stop_process()

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("MCP client is closed")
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
    ) -> dict[str, Any]:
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
                if response.status_code >= 400:
                    body = await response.aread()
                    raise RuntimeError(
                        f"MCP endpoint returned HTTP {response.status_code}: "
                        f"{body.decode('utf-8', 'replace')}"
                    )
                session_id = response.headers.get("Mcp-Session-Id")
                if session_id:
                    self._session_id = session_id
                content_type = response.headers.get("content-type", "").lower()
                if "text/event-stream" in content_type:
                    # Return as soon as the matching frame arrives; the server
                    # may keep the stream open afterwards.
                    return await _read_sse_rpc_response(response, request_id)
                body = await response.aread()
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"MCP request timed out: {method}") from exc
        except httpx.InvalidURL as exc:
            raise ValueError(f"MCP endpoint is not a valid URL: {exc}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"MCP request failed ({method}): {exc}") from exc
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise ValueError(
                f"MCP response was not JSON: {body.decode('utf-8', 'replace')}"
            ) from exc
        return _parse_response(data)

    async def _notify(self, method: str) -> None:
        if self._command is not None:
            await self._notify_stdio(method)
        else:
            await self._notify_http(method)

    async def _notify_http(self, method: str) -> None:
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
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"MCP notification timed out: {method}") from exc
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            raise RuntimeError(f"MCP notification failed ({method}): {exc}") from exc
        if not response.is_success:
            raise RuntimeError(
                f"MCP notification returned HTTP {response.status_code}: "
                f"{response.text}"
            )

    async def _notify_stdio(self, method: str) -> None:
        async with self._stdio_lock:
            await self._ensure_process()
            process = self._process
            assert process is not None
            assert process.stdin is not None
            try:
                line = json.dumps({"jsonrpc": "2.0", "method": method})
                process.stdin.write((line + "\n").encode())
                await process.stdin.drain()
            except (OSError, RuntimeError) as exc:
                raise RuntimeError("MCP stdio process is not writable") from exc

    async def _request_stdio(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        async with self._stdio_lock:
            await self._ensure_process()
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
                raise RuntimeError("MCP stdio process is not writable") from exc
            try:
                return await asyncio.wait_for(
                    self._read_stdio_lines(request_id), self._timeout_sec
                )
            except TimeoutError as exc:
                await self._stop_process()
                raise TimeoutError(
                    f"MCP stdio response timed out: {method}"
                ) from exc

    async def _ensure_process(self) -> None:
        if self._process is not None:
            return
        if not self._command:
            raise RuntimeError("MCP stdio command is empty")
        env = None
        if self._env is not None:
            env = {**os.environ, **self._env}
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"failed to start MCP stdio process {self._command!r}"
            ) from exc
        stderr = self._process.stderr
        if stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr(stderr))

    async def _drain_stderr(self, stderr: asyncio.StreamReader) -> None:
        """Keep the stderr pipe flowing and surface it in the logs."""
        while True:
            line = await stderr.readline()
            if not line:
                return
            _LOG.warning("MCP stderr: %s", line.decode("utf-8", "replace").rstrip())

    async def _read_stdio_lines(self, request_id: int) -> dict[str, Any]:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        while True:
            line = await process.stdout.readline()
            if not line:
                raise RuntimeError("MCP stdio process exited")
            text = line.decode("utf-8", "replace").strip()
            if not text:
                continue
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise ValueError(
                    f"MCP stdio response was not JSON: {text}"
                ) from exc
            if not isinstance(data, dict):
                raise ValueError(f"MCP stdio response is not an object: {text}")
            if data.get("id") != request_id:
                # Server notifications and requests are not part of this client.
                continue
            return _parse_response(data)

    async def _stop_process(self) -> None:
        process = self._process
        self._process = None
        stderr_task = self._stderr_task
        self._stderr_task = None
        if stderr_task is not None:
            stderr_task.cancel()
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
