"""Tests for AG-UI SSE endpoint, server-owned SQLite thread history, frontend approval tool, and PWA hosting."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from my_agents.ag_ui import AgUIThreadStore
from my_agents.config import Settings
from my_agents.main import create_app
from my_agents.sandbox import BashSandbox


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "workspace_path": tmp_path / "workspace",
        "obsidian_vault_path": tmp_path / "vault",
        "db_path": tmp_path / "my_agents.db",
        "sandbox_mode": "local_dev",
        "llm_base_url": "",
        "llm_model": "",
    }
    data.update(overrides)
    return Settings(**data)


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for chunk in body.strip().split("\n\n"):
        if not chunk.strip():
            continue
        data_lines = [line[5:].lstrip() for line in chunk.splitlines() if line.startswith("data:")]
        if not data_lines:
            continue
        events.append(json.loads("\n".join(data_lines)))
    return events


def _run_payload(
    thread_id: str,
    run_id: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "threadId": thread_id,
        "runId": run_id,
        "protocolVersion": "1.0",
        "state": {},
        "messages": messages,
        "tools": tools or [],
        "context": [],
        "forwardedProps": {},
    }


def _request_approval_tool() -> dict[str, Any]:
    return {
        "name": "request_approval",
        "description": "Ask the user to approve an action before executing it.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "detail": {"type": "string"},
            },
            "required": ["action"],
        },
    }


def test_ag_ui_server_owned_history_new_turn_only(tmp_path: Path) -> None:
    seen_calls: list[list[ModelMessage]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_calls.append(list(messages))
        turn = len(seen_calls)
        yield f"reply-{turn}"

    settings = _settings(tmp_path)
    model = FunctionModel(stream_function=stream_fn)
    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_model=model,
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload("thread-1", "run-1", [{"id": "u1", "role": "user", "content": "hello"}]),
        )
        assert r1.status_code == 200
        assert r1.headers["content-type"].startswith("text/event-stream")
        events1 = _parse_sse_events(r1.text)
        assert [ev["type"] for ev in events1] == [
            "RUN_STARTED",
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "RUN_FINISHED",
        ]
        assert events1[2]["delta"] == "reply-1"

        # Turn 2 sends ONLY the new message, with no prior history.
        r2 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload("thread-1", "run-2", [{"id": "u2", "role": "user", "content": "follow-up"}]),
        )
        assert r2.status_code == 200
        events2 = _parse_sse_events(r2.text)
        assert events2[-1]["type"] == "RUN_FINISHED"
        assert events2[2]["delta"] == "reply-2"

        assert len(seen_calls) == 2
        assert len(seen_calls[1]) == 3
        first_part = seen_calls[1][0].parts[0]
        second_part = seen_calls[1][1].parts[0]
        third_part = seen_calls[1][2].parts[0]
        assert isinstance(first_part, UserPromptPart) and first_part.content == "hello"
        assert isinstance(second_part, TextPart) and second_part.content == "reply-1"
        assert isinstance(third_part, UserPromptPart) and third_part.content == "follow-up"

        thread_res = client.get("/ag-ui/threads/thread-1/messages")
        assert thread_res.status_code == 200
        dumped = thread_res.json()
        assert dumped["threadId"] == "thread-1"
        assert [m["role"] for m in dumped["messages"]] == ["user", "assistant", "user", "assistant"]
        assert [m["content"] for m in dumped["messages"]] == ["hello", "reply-1", "follow-up", "reply-2"]

    # Restarting create_app against the same SQLite db_path restores the thread.
    app2 = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_model=model,
        enable_scheduler=False,
    )
    with TestClient(app2) as client2:
        restored = client2.get("/ag-ui/threads/thread-1/messages").json()
        assert len(restored["messages"]) == 4
        r3 = client2.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload("thread-1", "run-3", [{"id": "u3", "role": "user", "content": "after-restart"}]),
        )
        assert r3.status_code == 200
        assert len(seen_calls[2]) == 5


def test_ag_ui_frontend_approval_tool_and_bash_execution(tmp_path: Path) -> None:
    step = 0
    seen_calls: list[list[ModelMessage]] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        step += 1
        seen_calls.append(list(messages))
        if step == 1:
            yield {
                0: DeltaToolCall(
                    name="request_approval",
                    json_args=json.dumps({"action": "create marker", "detail": "echo approved > marker.txt"}),
                    tool_call_id="call_approve_1",
                )
            }
        elif step == 2:
            yield {
                0: DeltaToolCall(
                    name="execute_bash",
                    json_args=json.dumps({"command": "echo approved > marker.txt", "timeout_sec": 10}),
                    tool_call_id="call_bash_1",
                )
            }
        else:
            yield "marker created"

    settings = _settings(tmp_path)
    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_model=FunctionModel(stream_function=stream_fn),
        enable_scheduler=False,
    )
    tools = [_request_approval_tool()]

    with TestClient(app) as client:
        r1 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload(
                "thread-approve",
                "run-1",
                [{"id": "u1", "role": "user", "content": "write marker after asking"}],
                tools=tools,
            ),
        )
        assert r1.status_code == 200
        events1 = _parse_sse_events(r1.text)
        types1 = [ev["type"] for ev in events1]
        assert "TOOL_CALL_START" in types1
        assert "TOOL_CALL_END" in types1
        assert "TOOL_CALL_RESULT" not in types1
        assert events1[-1]["type"] == "RUN_FINISHED"
        assert events1[-1]["outcome"] == {"type": "success", "pendingToolCallIds": ["call_approve_1"]}

        # Reloading the thread before approval shows the pending frontend tool call.
        dumped_pending = client.get("/ag-ui/threads/thread-approve/messages").json()["messages"]
        assert dumped_pending[-1]["role"] == "assistant"
        assert dumped_pending[-1]["toolCalls"][0]["id"] == "call_approve_1"
        assert dumped_pending[-1]["toolCalls"][0]["function"]["name"] == "request_approval"

        # Turn 2 sends ONLY the ToolMessage for the approval call.
        r2 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload(
                "thread-approve",
                "run-2",
                [
                    {
                        "id": "tm1",
                        "role": "tool",
                        "toolCallId": "call_approve_1",
                        "content": json.dumps({"approved": True}),
                    }
                ],
                tools=tools,
            ),
        )
        assert r2.status_code == 200
        events2 = _parse_sse_events(r2.text)
        types2 = [ev["type"] for ev in events2]
        assert "TOOL_CALL_START" in types2
        assert "TOOL_CALL_RESULT" in types2
        assert "TEXT_MESSAGE_CONTENT" in types2
        assert events2[-1]["type"] == "RUN_FINISHED"
        assert events2[-1]["outcome"] == {"type": "success"}

    assert (settings.workspace_path / "marker.txt").read_text().strip() == "approved"
    # Model step 2 saw UserPrompt -> ToolCall(request_approval) -> ToolReturn(approved=True)
    last_req_parts = seen_calls[1][-1].parts
    assert isinstance(last_req_parts[0], ToolReturnPart)
    assert last_req_parts[0].tool_name == "request_approval"
    assert last_req_parts[0].content == {"approved": True}


def test_ag_ui_injects_vault_memory_index_dynamically(tmp_path: Path) -> None:
    seen_instructions: list[str | None] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_instructions.append(info.instructions)
        yield "ok"

    settings = _settings(tmp_path)
    settings.obsidian_vault_path.mkdir(parents=True, exist_ok=True)
    (settings.obsidian_vault_path / "MEMORY.md").write_text("Remember: prefer uv.", encoding="utf-8")

    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_model=FunctionModel(stream_function=stream_fn),
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload("thread-mem", "run-1", [{"id": "u1", "role": "user", "content": "hi"}]),
        )
        assert r1.status_code == 200
        assert seen_instructions[0] is not None
        assert "Remember: prefer uv." in seen_instructions[0]

        (settings.obsidian_vault_path / "MEMORY.md").write_text("Remember: use pytest.", encoding="utf-8")
        r2 = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload("thread-mem", "run-2", [{"id": "u2", "role": "user", "content": "again"}]),
        )
        assert r2.status_code == 200
        assert seen_instructions[1] is not None
        assert "Remember: use pytest." in seen_instructions[1]


def test_ag_ui_preserves_compaction_part_across_runs(tmp_path: Path) -> None:
    seen_calls: list[list[ModelMessage]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_calls.append(list(messages))
        yield "continued"

    settings = _settings(tmp_path)
    store = AgUIThreadStore(settings.db_path)
    store.save(
        "thread-compact",
        [
            ModelRequest(parts=[UserPromptPart(content="earlier turn")]),
            ModelResponse(
                parts=[
                    CompactionPart(content="Compacted summary of earlier turn"),
                    TextPart(content="earlier reply"),
                ]
            ),
        ],
    )

    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_model=FunctionModel(stream_function=stream_fn),
        ag_ui_store=store,
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        res = client.post(
            "/ag-ui",
            headers={"Accept": "text/event-stream"},
            json=_run_payload(
                "thread-compact",
                "run-next",
                [{"id": "u2", "role": "user", "content": "new turn"}],
            ),
        )
        assert res.status_code == 200
        events = _parse_sse_events(res.text)
        assert events[-1]["type"] == "RUN_FINISHED"

    assert len(seen_calls) == 1
    assert isinstance(seen_calls[0][1], ModelResponse)
    compaction_parts = [p for p in seen_calls[0][1].parts if isinstance(p, CompactionPart)]
    assert len(compaction_parts) == 1
    assert compaction_parts[0].content == "Compacted summary of earlier turn"


def test_ag_ui_validation_and_error_responses(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = AgUIThreadStore(settings.db_path)
    store.save(
        "thread-del",
        [
            ModelRequest(parts=[UserPromptPart(content="hello")]),
            ModelResponse(parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c1")]),
        ],
    )
    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        ag_ui_store=store,
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        wrong_ct = client.post("/ag-ui", content=b"{}", headers={"Content-Type": "text/plain"})
        assert wrong_ct.status_code == 415

        bad_json = client.post("/ag-ui", content=b"not-json", headers={"Content-Type": "application/json"})
        assert bad_json.status_code == 422

        missing_llm = client.post(
            "/ag-ui",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            json=_run_payload("thread-x", "run-x", [{"id": "u1", "role": "user", "content": "hi"}]),
        )
        assert missing_llm.status_code == 503
        assert missing_llm.json()["code"] == "llm_not_configured"

        deleted = client.delete("/ag-ui/threads/thread-del")
        assert deleted.status_code == 200
        assert deleted.json() == {"threadId": "thread-del", "deleted": True}
        assert client.get("/ag-ui/threads/thread-del/messages").json() == {
            "threadId": "thread-del",
            "messages": [],
        }


def test_pwa_static_serving_and_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    missing_dist = tmp_path / "missing_pwa_dist"
    app_missing = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        pwa_dist_dir=missing_dist,
        enable_scheduler=False,
    )
    with TestClient(app_missing) as client_missing:
        res = client_missing.get("/pwa/")
        assert res.status_code == 503
        assert res.json()["code"] == "pwa_not_built"

    pwa_dist = tmp_path / "pwa_dist"
    pwa_dist.mkdir()
    (pwa_dist / "index.html").write_text("<!doctype html><html><body>my-agents pwa</body></html>", encoding="utf-8")
    (pwa_dist / "manifest.webmanifest").write_text('{"name":"my-agents"}', encoding="utf-8")
    (pwa_dist / "sw.js").write_text("self.addEventListener('install', () => {});", encoding="utf-8")

    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        pwa_dist_dir=pwa_dist,
        enable_scheduler=False,
    )
    with TestClient(app) as client:
        redirect = client.get("/pwa", follow_redirects=False)
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "/pwa/"

        index = client.get("/pwa/")
        assert index.status_code == 200
        assert "my-agents pwa" in index.text

        manifest = client.get("/pwa/manifest.webmanifest")
        assert manifest.status_code == 200
        assert "manifest+json" in manifest.headers["content-type"]

        sw = client.get("/pwa/sw.js")
        assert sw.status_code == 200
        assert "javascript" in sw.headers["content-type"]
