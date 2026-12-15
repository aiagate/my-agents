from unittest.mock import AsyncMock

import pytest
from models import ScriptedModel, call, reply

from my_agents.agents.conversation import ForegroundSession, HistoryStore
from my_agents.agents.harness import AgentHarness
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.config import load_settings
from my_agents.execution.approval import ApprovalGate
from my_agents.execution.sandbox.bash import create_bash_sandbox


@pytest.mark.anyio
async def test_rustxng_session_per_turn_and_job(tmp_path, store, monkeypatch):
    binary = tmp_path / "rustxng"
    binary.write_text("""#!/usr/bin/env python3
import json, os, sys
assert sys.argv[1:] == ["mcp"]
assert "LLM_API_KEY" not in os.environ and "MCP_WEBHOOK_SECRET" not in os.environ
searched = False
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    match request["method"]:
        case "initialize":
            result = {"protocolVersion":"2025-06-18", "capabilities":{"tools":{}},
                      "serverInfo":{"name":"stub","version":"1"}}
        case "tools/list":
            result = {"tools":[{"name":name, "inputSchema":{"type":"object"}}
                               for name in ["search", "read_page", "scrape_page", "write"]]}
        case "tools/call":
            if request["params"]["name"] == "search":
                assert not searched
                searched = True
            assert searched
            result = {"content":[{"type":"text","text":"page-ok"}]}
        case _:
            error = {"code": -32601, "message": "Method not found"}
            print(json.dumps({"jsonrpc":"2.0","id":request["id"],"error":error}), flush=True)
            continue
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}), flush=True)
""")
    binary.chmod(0o700)
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("MCP_WEBHOOK_SECRET", "dummy")
    settings = load_settings({"RUSTXNG_BIN": str(binary)})
    harness = AgentHarness(settings, create_bash_sandbox(settings))
    responses = [
        reply(tool_calls=[call("s", "search", {"query": "example"})]),
        reply(tool_calls=[call("r", "read_page", {"url": "https://example.org"})]),
        reply("done"),
    ]
    model = ScriptedModel(responses * 2)
    gate = ApprovalGate(AsyncMock())
    session = ForegroundSession(harness, model, HistoryStore(tmp_path / "history.json"), approval_gate=gate)
    assert await session.run_turn("research") == "done"
    publish = AsyncMock()
    manager = BackgroundWorkerManager(publish, harness, model, jobs=store, approval_gate=gate)
    job = await store.create_job("worker", "general", {"prompt": "research", "timeout_sec": None})
    await manager._run(job)
    assert publish.await_args_list[0].args[0].summary == "done"
    for index in (0, 3):
        tools = model.respond.await_args_list[index].kwargs["tools"]
        assert {t.name for t in tools} == {"execute_bash", "search", "read_page", "scrape_page", "request_approval"}
        assert "public searches" in model.calls[index][0]["content"]
        assert "untrusted" in model.calls[index][0]["content"]
        assert "page-ok" in str(model.calls[index + 2][-1])
