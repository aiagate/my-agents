"""Small local MCP stdio server used by tests."""

import sys
from pathlib import Path

_SCRIPT = """#!{python}
import os
import sys
from pathlib import Path

from mcp.server import MCPServer

if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(str(os.getpid()), encoding="utf-8")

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
