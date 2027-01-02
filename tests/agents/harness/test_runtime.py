"""Harness toolsets and generic MCP integration."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp_server import write_mcp_server
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import PrefixedToolset
from pydantic_ai.usage import RunUsage

from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.mac_calendar import calendar_tools
from my_agents.agents.harness.tool import approval_hooks, approval_tools
from my_agents.config import Settings
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalGate


class FakeSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = None

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        return BashResult("", "", 0, False, 1)


def _settings(tmp_path: Path, *, mcp_config_path: Path | None = None) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "db",
        mcp_config_path=mcp_config_path,
    )


def _config(tmp_path: Path, servers: dict) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return path


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


class RecordingSandbox(FakeSandbox):
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.calls.append((command, timeout_sec))
        return BashResult("ok", "", 0, False, 1)


def test_without_mcp_config_no_toolsets(tmp_path: Path) -> None:
    harness = AgentHarness(_settings(tmp_path), FakeSandbox())

    assert harness.mcp_toolsets() == []
    assert set(harness.tools().tools) == {"execute_bash", "view_media"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scheduler_enabled", "calendar_enabled"),
    [(False, False), (False, True), (True, False), (True, True)],
)
async def test_shared_tool_sets_match_between_foreground_and_worker(
    tmp_path: Path, scheduler_enabled: bool, calendar_enabled: bool
) -> None:
    from my_agents.main import create_app

    settings = _settings(tmp_path).model_copy(update={"mac_calendar_enabled": calendar_enabled})
    parent = ScriptedModel([reply("parent done", ())] * 4)
    worker = ScriptedModel([reply("worker done", ())])
    app = create_app(
        settings,
        llm=parent,
        worker_llm=worker,
        bash_sandbox=FakeSandbox(),
        enable_scheduler=scheduler_enabled,
    )
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        assert await app.state.session.run_turn("hello") == "parent done"
        job = await app.state.workers.submit("work")
        while (await app.state.workers.get_job(job.job_id)).status != "completed":
            await asyncio.sleep(0.01)

    parent_tools = {
        tool.name: (tool.description, tool.parameters_json_schema)
        for tool in parent.respond.await_args_list[0].kwargs["tools"]
    }
    worker_tools = {
        tool.name: (tool.description, tool.parameters_json_schema)
        for tool in worker.respond.await_args_list[0].kwargs["tools"]
    }
    assert set(parent_tools) - set(worker_tools) == {"dispatch_worker", "list_workers", "stop_worker"}
    assert set(worker_tools) - set(parent_tools) == set()
    assert {name: spec for name, spec in parent_tools.items() if name in worker_tools} == worker_tools
    schedule_tools = {"schedule_task", "list_scheduled_tasks", "update_scheduled_task", "delete_scheduled_task"}
    assert (schedule_tools <= set(parent_tools)) is scheduler_enabled
    assert (schedule_tools <= set(worker_tools)) is scheduler_enabled
    if scheduler_enabled:
        assert "schedule_task(task={" in parent_tools["schedule_task"][0]
        assert "never include `type`" in parent_tools["update_scheduled_task"][0]
    assert (set(calendar_tools().tools) <= set(parent_tools)) is calendar_enabled
    assert (set(calendar_tools().tools) <= set(worker_tools)) is calendar_enabled

    parent_prompt = parent.calls[0][0]["content"]
    worker_prompt = worker.calls[0][0]["content"]
    assert parent_prompt.startswith("## Conversation")
    assert worker_prompt.startswith("## Background work")
    assert ("Use schedule_task" in parent_prompt) is scheduler_enabled
    assert ("Use schedule_task" in worker_prompt) is scheduler_enabled
    assert ("update_scheduled_task" in parent_prompt) is scheduler_enabled
    assert ("request_approval before updating or deleting" in worker_prompt) is scheduler_enabled


@pytest.mark.anyio
async def test_execute_bash_description_states_required_fields_and_example(tmp_path: Path) -> None:
    toolset = AgentHarness(_settings(tmp_path), FakeSandbox()).tools()

    tool_def = (await toolset.get_tools(_ctx()))["execute_bash"].tool_def

    assert tool_def.description is not None
    assert "required" in tool_def.description
    assert 'execute_bash(command="ls -la", timeout_sec=30)' in tool_def.description
    schema = tool_def.parameters_json_schema
    assert schema["required"] == ["command", "timeout_sec"]
    assert "required" in schema["properties"]["command"]["description"]
    assert "Positive integer" in schema["properties"]["timeout_sec"]["description"]
    assert schema["properties"]["timeout_sec"]["type"] == "integer"
    assert schema["properties"]["timeout_sec"]["exclusiveMinimum"] == 0
    assert "default" not in schema["properties"]["timeout_sec"]


@pytest.mark.anyio
async def test_execute_bash_missing_timeout_retries_corrected_calls(tmp_path: Path) -> None:
    sandbox = RecordingSandbox()
    llm = ScriptedModel(
        [
            reply(
                "",
                [
                    call("missing-1", "execute_bash", {"command": "pwd"}),
                    call("missing-2", "execute_bash", {"command": "ls"}),
                ],
            ),
            reply(
                "",
                [
                    call("fixed-1", "execute_bash", {"command": "pwd", "timeout_sec": 5}),
                    call("fixed-2", "execute_bash", {"command": "ls", "timeout_sec": 10}),
                ],
            ),
            reply("done"),
        ]
    )
    agent = Agent(llm, toolsets=[AgentHarness(_settings(tmp_path), sandbox).tools()])

    result = await agent.run("run")

    assert result.output == "done"
    assert sandbox.calls == [("pwd", 5), ("ls", 10)]
    retried = [json.loads(message["content"]) for message in llm.calls[1] if message["role"] == "tool"]
    assert len(retried) == 2
    assert all(detail[0]["type"] == "missing" and detail[0]["loc"] == ["timeout_sec"] for detail in retried)
    assert all(detail[0]["msg"] == "Field required" for detail in retried)


def test_mcp_config_loads_stdio_and_http_servers_with_env_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    monkeypatch.setenv("MCP_SERVER_SCRIPT", str(script))
    monkeypatch.setenv("MCP_HOST", "127.0.0.1")
    config = _config(
        tmp_path,
        {
            "local": {"command": sys.executable, "args": ["${MCP_SERVER_SCRIPT}"]},
            "remote": {"url": "http://${MCP_HOST}:8765/mcp"},
        },
    )
    harness = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox())

    local, remote = harness.mcp_toolsets()

    assert isinstance(local, PrefixedToolset)
    assert isinstance(local.wrapped, MCPToolset)
    assert local.prefix == "local"
    assert local.wrapped.client.transport.command == sys.executable
    assert local.wrapped.client.transport.args == [str(script)]
    assert local.wrapped.client.transport.keep_alive is False
    assert local.wrapped.tool_error_behavior == "failed"
    assert isinstance(remote, PrefixedToolset)
    assert isinstance(remote.wrapped, MCPToolset)
    assert remote.prefix == "remote"
    assert remote.wrapped.client.transport.url == "http://127.0.0.1:8765/mcp"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, {"srv_echo", "srv_ping", "srv_hidden", "srv_fail"}),
        ({"tools": ["echo"]}, {"srv_echo"}),
        ({"tools": []}, set()),
        ({"exclude_tools": ["ping"]}, {"srv_echo", "srv_hidden", "srv_fail"}),
        ({"tools": ["echo", "ping"], "exclude_tools": ["ping"]}, {"srv_echo"}),
    ],
)
async def test_mcp_tool_filters_use_raw_tool_names(tmp_path: Path, filters: dict, expected: set[str]) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = _config(tmp_path, {"srv": {"command": sys.executable, "args": [str(script)], **filters}})
    [toolset] = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox()).mcp_toolsets()

    assert set(await toolset.get_tools(_ctx())) == expected


@pytest.mark.anyio
async def test_mcp_tool_filters_only_apply_to_the_configured_server(tmp_path: Path) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = _config(
        tmp_path,
        {
            "first": {"command": sys.executable, "args": [str(script)], "tools": ["echo"]},
            "second": {"command": sys.executable, "args": [str(script)]},
        },
    )
    first, second = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox()).mcp_toolsets()

    assert set(await first.get_tools(_ctx())) == {"first_echo"}
    assert set(await second.get_tools(_ctx())) == {"second_echo", "second_ping", "second_hidden", "second_fail"}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tools", "not_a_list"),
        ("tools", [1]),
        ("exclude_tools", "not_a_list"),
        ("exclude_tools", ["echo", None]),
    ],
)
def test_mcp_tool_filters_reject_invalid_types(tmp_path: Path, key: str, value: object) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = _config(tmp_path, {"srv": {"command": sys.executable, "args": [str(script)], key: value}})
    harness = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox())

    with pytest.raises(ValueError, match=key):
        harness.mcp_toolsets()


@pytest.mark.anyio
async def test_mcp_tools_work_with_approval_hooks(tmp_path: Path) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = _config(tmp_path, {"cua": {"command": sys.executable, "args": [str(script)]}})
    harness = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox())
    requests = []

    async def on_request(request):
        requests.append(request)

    gate = ApprovalGate(on_request=on_request)
    llm = ScriptedModel(
        [
            reply("", [call("ask", "request_approval", {"action": "click the button", "detail": "submits form"})]),
            reply("", [call("mcp", "cua_echo", {"text": "hello"})]),
            reply("done"),
        ]
    )
    agent = Agent(llm, toolsets=[approval_tools(gate), *harness.mcp_toolsets()])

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
    assert len(requests) == 1
    assert gate.pending_requests() == []
    assert llm.calls[-1][-1]["content"] == "hello"


@pytest.mark.anyio
async def test_stdio_mcp_subprocess_exits_after_toolset_context(tmp_path: Path) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    pid_file = tmp_path / "server.pid"
    config = _config(tmp_path, {"srv": {"command": sys.executable, "args": [str(script), str(pid_file)]}})
    [toolset] = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox()).mcp_toolsets()

    assert isinstance(toolset, PrefixedToolset)
    assert isinstance(toolset.wrapped, MCPToolset)
    assert toolset.wrapped.client.transport.keep_alive is False
    assert toolset.wrapped.tool_error_behavior == "failed"

    async with toolset:
        assert set(await toolset.get_tools(_ctx())) == {"srv_echo", "srv_ping", "srv_hidden", "srv_fail"}
        pid = int(pid_file.read_text(encoding="utf-8"))
        os.kill(pid, 0)

    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail(f"MCP stdio subprocess {pid} is still alive")


@pytest.mark.anyio
async def test_mcp_tool_errors_reach_model_without_exhausting_tool_retry_budget(tmp_path: Path) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    invocations = tmp_path / "invocations.log"
    config = _config(
        tmp_path,
        {"cua": {"command": sys.executable, "args": [str(script), str(tmp_path / "pid"), str(invocations)]}},
    )
    harness = AgentHarness(_settings(tmp_path, mcp_config_path=config), FakeSandbox())
    llm = ScriptedModel(
        [
            reply("", [call("fail-1", "cua_fail", {"message": "screenshot_context_missing"})]),
            reply("", [call("fail-2", "cua_fail", {"message": "click_failed"})]),
            reply("done"),
        ]
    )
    agent = Agent(llm, toolsets=harness.mcp_toolsets())

    result = await agent.run("go")

    assert result.output == "done"
    assert invocations.read_text(encoding="utf-8").splitlines() == ["screenshot_context_missing", "click_failed"]
    assert "screenshot_context_missing" in json.dumps(llm.calls[1])
    assert "click_failed" in json.dumps(llm.calls[2])
