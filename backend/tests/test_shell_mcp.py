import json
from pathlib import Path

from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from flow_res import Ok
from pydantic import SecretStr
from pydantic_ai.mcp import MCPToolset

from my_agents.core.types import AppErrorKind
from my_agents.shell.mcp import (
    HttpMcpServer,
    StdioMcpServer,
    build_toolsets,
    parse_mcp_servers,
)
from tests.helpers import assert_err


def test_parse_mcp_servers_handles_none_stdio_and_http() -> None:
    empty = parse_mcp_servers(None)
    assert isinstance(empty, Ok)
    assert empty.value == ()

    raw = json.dumps(
        {
            "local": {
                "command": "python",
                "args": ["-m", "demo"],
                "env": {"TOOL_KEY": "tsec"},
                "cwd": "/tmp",
            },
            "remote": {
                "url": "https://example.com/mcp",
                "headers": {"Authorization": "Bearer hsec"},
            },
        }
    )
    parsed = parse_mcp_servers(raw)
    assert isinstance(parsed, Ok)
    stdio, http = parsed.value
    assert isinstance(stdio, StdioMcpServer)
    assert isinstance(http, HttpMcpServer)
    assert (stdio.name, stdio.command, stdio.args, stdio.cwd) == (
        "local",
        "python",
        ("-m", "demo"),
        Path("/tmp"),
    )
    assert stdio.env[0][1].get_secret_value() == "tsec"
    assert http.url.get_secret_value() == "https://example.com/mcp"
    assert http.headers[0][1].get_secret_value() == "Bearer hsec"


def test_parse_mcp_servers_rejects_malformed_configs() -> None:
    cases = [
        ("{", "valid JSON"),
        ("[]", "JSON object"),
        ('{"": {}}', "non-empty strings"),
        ('{"bad": 123}', "Invalid MCP server 'bad'"),
        (
            '{"bad": {"command": "py", "extra": 1}}',
            "Invalid MCP server 'bad' field 'extra'",
        ),
        (
            '{"bad": {"url": "https://x", "command": "py"}}',
            "either 'url' or 'command'",
        ),
        ('{"bad": {"url": "ftp://x"}}', "http:// or https://"),
        (
            '{"bad": {"command": "py", "events": {"name": "location.recorded",'
            ' "callback_url": "https://agent.example/webhook"}}}',
            "Invalid MCP server 'bad': events require 'url'.",
        ),
        (
            '{"bad": {"url": "https://mcp.example/mcp",'
            ' "headers": {"Authorization": "Bearer example"},'
            ' "events": {"name": "location.recorded",'
            ' "callback_url": "http://agent.example/webhook"}}}',
            "Invalid MCP server 'bad' field 'events': callback_url must use HTTPS.",
        ),
        ('{"bad": {"headers": {"X-A": "1"}}}', "headers require 'url'"),
        ('{"bad": {}}', "requires 'command' or 'url'"),
        (
            '{"bad": {"command": "py", "cwd": "~nonexistent_user_zzz"}}',
            "field 'cwd': Could not determine home directory",
        ),
    ]
    for raw, needle in cases:
        assert_err(
            parse_mcp_servers(raw),
            kind=AppErrorKind.VALIDATION,
            message_contains=needle,
        )


def test_build_toolsets_inherits_stdio_env_and_enables_instructions() -> None:
    specs = (
        StdioMcpServer(
            name="stdio_srv",
            command="python",
            args=("-V",),
            env=(("API_TOKEN", SecretStr("child-secret")),),
            cwd=Path("/tmp"),
        ),
        HttpMcpServer(
            name="http_srv",
            url=SecretStr("https://mcp.example.com"),
            headers=(("X-Key", SecretStr("hdr-secret")),),
        ),
    )
    base_env = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "LLM_API_KEY": "inherited-from-parent",
    }
    toolsets = build_toolsets(specs, base_env=base_env)
    assert len(toolsets) == 2

    stdio_ts, http_ts = (toolset.wrapped for toolset in toolsets)
    assert isinstance(stdio_ts, MCPToolset)
    assert isinstance(http_ts, MCPToolset)
    assert stdio_ts.include_instructions is True
    assert isinstance(stdio_ts.client.transport, StdioTransport)
    assert stdio_ts.client.transport.env == {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "LLM_API_KEY": "inherited-from-parent",
        "API_TOKEN": "child-secret",
    }
    assert stdio_ts.client.transport.cwd == "/tmp"

    assert http_ts.include_instructions is True
    assert isinstance(http_ts.client.transport, StreamableHttpTransport)
    assert http_ts.client.transport.headers == {"X-Key": "hdr-secret"}


def test_parse_webhook_subscription_for_authenticated_https_mcp() -> None:
    data = {
        "locations": {
            "url": "https://mcp.example/mcp",
            "headers": {"Authorization": "Bearer example"},
            "events": {
                "name": "location.recorded",
                "arguments": {"tid": "IP"},
                "callback_url": "https://agent.example/mcp/webhooks/locations",
            },
        },
    }
    parsed = parse_mcp_servers(json.dumps(data))
    assert isinstance(parsed, Ok)
    (server,) = parsed.value
    assert isinstance(server, HttpMcpServer)
    assert server.events is not None
    assert server.events.arguments == {"tid": "IP"}

    data["locations"]["url"] = "http://mcp.example/mcp"
    assert_err(
        parse_mcp_servers(json.dumps(data)),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid MCP server 'locations': events require HTTPS and authenticated MCP headers.",
    )
