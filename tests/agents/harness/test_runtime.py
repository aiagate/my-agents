"""Harness toolsets and raw CUA MCP integration."""

import asyncio
import sys
from pathlib import Path

import pytest
from fastmcp.client.transports import StdioTransport
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.tool import approval_hooks, approval_tools
from my_agents.config import Settings
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalGate


class FakeSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = None

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        return BashResult("", "", 0, False, 1)


def _settings(tmp_path: Path, *, cua_driver_bin: str = "") -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "db",
        cua_driver_bin=cua_driver_bin,
    )


def _driver(tmp_path: Path) -> Path:
    path = tmp_path / "cua-driver"
    path.write_text(
        f"""#!{sys.executable}
from mcp.server import MCPServer

server = MCPServer("cua-server")


@server.tool()
def echo(text: str) -> str:
    return text


server.run()
""",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_cua_driver_is_connected_as_raw_mcp_toolset(tmp_path: Path) -> None:
    driver = _driver(tmp_path)
    harness = AgentHarness(_settings(tmp_path, cua_driver_bin=str(driver)), FakeSandbox())

    [toolset] = harness.cua_toolsets()
    assert isinstance(toolset, MCPToolset)
    transport = toolset.client.transport
    assert isinstance(transport, StdioTransport)
    assert transport.command == str(driver)
    assert transport.args == ["mcp"]

    assert AgentHarness(_settings(tmp_path), FakeSandbox()).cua_toolsets() == []
    assert set(AgentHarness(_settings(tmp_path), FakeSandbox()).tools().tools) == {"execute_bash"}


@pytest.mark.anyio
async def test_cua_mcp_tools_work_with_approval_hooks(tmp_path: Path) -> None:
    harness = AgentHarness(_settings(tmp_path, cua_driver_bin=str(_driver(tmp_path))), FakeSandbox())
    events = []

    async def publish(event):
        events.append(event)

    gate = ApprovalGate(publish)
    llm = ScriptedModel(
        [
            reply("", [call("ask", "request_approval", {"action": "click the button", "detail": "submits form"})]),
            reply("", [call("mcp", "echo", {"text": "hello"})]),
            reply("done"),
        ]
    )
    agent = Agent(llm, toolsets=[approval_tools(gate), *harness.cua_toolsets()])

    async def approve():
        while not gate.pending_requests():
            await asyncio.sleep(0.01)
        [pending] = gate.pending_requests()
        assert (pending.task_id, pending.action_summary, pending.reason) == (
            "turn-1",
            "click the button",
            "submits form",
        )
        assert gate.resolve(pending.request_id, True)

    approver = asyncio.create_task(approve())
    try:
        with Agent.parallel_tool_call_execution_mode("sequential"):
            async with asyncio.timeout(10):
                result = await agent.run("do", run_id="turn-1", capabilities=[approval_hooks()])
    finally:
        await approver

    assert result.output == "done"
    assert events
    assert gate.pending_requests() == []
    assert llm.calls[-1][-1]["content"] == "hello"
