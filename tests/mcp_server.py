"""Small local MCP stdio server used by tests."""

import sys
from pathlib import Path

_SCRIPT = """#!{python}
from mcp.server import MCPServer

server = MCPServer("test-server")


@server.tool()
def echo(text: str) -> str:
    return text


@server.tool()
def ping() -> str:
    return "pong"


@server.tool()
def hidden() -> str:
    return "hidden"


server.run()
"""


def write_mcp_server(path: Path) -> Path:
    path.write_text(_SCRIPT.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    return path
