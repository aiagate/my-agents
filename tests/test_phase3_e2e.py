"""Phase 3 E2E: CUA approvals, MCP webhooks and heartbeat integration."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.bus import HeartbeatEvent
from my_agents.config import Settings
from my_agents.llm import LLMResponse
from my_agents.main import create_app
from my_agents.sandbox import BashSandbox


class FakeLLM:
    def __init__(self, reply: str = "handled") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None):
        self.calls.append(messages)
        return LLMResponse(self.reply, ())


def _settings(tmp_path: Path, *, auto_approve: bool) -> Settings:
    return Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        cua_auto_approve=auto_approve,
        cua_timeout_sec=30,
    )


def _client(tmp_path: Path, *, auto_approve: bool = False) -> tuple[TestClient, Any]:
    settings = _settings(tmp_path, auto_approve=auto_approve)
    app = create_app(settings, llm=FakeLLM(), bash_sandbox=BashSandbox(settings.workspace_path))
    return TestClient(app), app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[tuple[TestClient, Any]]:
    test_client, app = _client(tmp_path)
    with test_client:
        yield test_client, app


def _wait_for_approval(client: TestClient, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pending = client.get("/api/approvals").json()
        if pending:
            return pending[0]
        time.sleep(0.02)
    raise AssertionError("no approval request appeared")


def test_cua_auto_approve_runs_without_gate(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path, auto_approve=True)
    with test_client:
        result = test_client.portal.call(app.state.cua_runner.run, "t-auto", "click the button")
        assert "click the button" in result.output
        assert app.state.approvals.pending_requests() == []


def test_cua_approval_via_http_api(client) -> None:
    test_client, app = client
    assert test_client.get("/api/approvals").json() == []

    with test_client.websocket_connect("/ws") as ws:
        run = test_client.portal.start_task_soon(
            app.state.cua_runner.run, "t-http", "delete a file", {"approval": "require"}
        )
        broadcast = ws.receive_json()
        request_id = broadcast["request_id"]
        assert broadcast["type"] == "approval_request"
        assert broadcast["task_id"] == "t-http"
        assert broadcast["reason"] == ""

        pending = test_client.get("/api/approvals").json()
        assert [item["request_id"] for item in pending] == [request_id]

        response = test_client.post("/api/approvals", json={"request_id": request_id, "approved": True})
        assert response.status_code == 200
        assert response.json() == {"request_id": request_id, "approved": True, "resolved": True}

        assert "delete a file" in run.result(timeout=5).output

    assert test_client.get("/api/approvals").json() == []


def test_cua_approval_via_websocket_denies(client) -> None:
    test_client, app = client
    with test_client.websocket_connect("/ws") as ws:
        run = test_client.portal.start_task_soon(
            app.state.cua_runner.run, "t-ws", "format the disk", {"approval": "require"}
        )
        request = ws.receive_json()
        ws.send_json(
            {"type": "approval_response", "request_id": request["request_id"], "approved": False}
        )
        ack = ws.receive_json()

    assert ack == {
        "type": "approval_ack",
        "request_id": request["request_id"],
        "approved": False,
        "resolved": True,
    }
    with pytest.raises(PermissionError):
        run.result(timeout=5)


def test_pending_approval_is_replayed_on_connect(client) -> None:
    test_client, app = client
    # Start the CUA run before any socket is connected.
    run = test_client.portal.start_task_soon(
        app.state.cua_runner.run, "t-replay", "step outside", {"approval": "require"}
    )
    pending = _wait_for_approval(test_client)
    with test_client.websocket_connect("/ws") as ws:
        replayed = ws.receive_json()
    assert replayed["type"] == "approval_request"
    assert replayed["request_id"] == pending["request_id"]
    assert test_client.post(
        "/api/approvals", json={"request_id": pending["request_id"], "approved": False}
    ).json()["resolved"] is True
    with pytest.raises(PermissionError):
        run.result(timeout=5)


def test_approval_validation(client) -> None:
    test_client, _ = client
    assert test_client.post("/api/approvals", json={"approved": True}).status_code == 400
    assert test_client.post("/api/approvals", json={"request_id": "x"}).status_code == 400
    assert test_client.post(
        "/api/approvals", json={"request_id": "missing", "approved": True}
    ).json() == {"request_id": "missing", "approved": True, "resolved": False}


def test_mcp_webhook_reaches_foreground(client) -> None:
    test_client, _ = client
    with test_client.websocket_connect("/ws") as ws:
        response = test_client.post(
            "/api/mcp/webhook",
            json={"source": "github", "event": "push", "message": "new commit"},
        )
        assert response.status_code == 202
        assert response.json()["status"] == "accepted"
        message = ws.receive_json()

    assert message["type"] == "assistant_message"
    assert message["text"] == "handled"


def test_mcp_webhook_validation(client) -> None:
    test_client, _ = client
    invalid_json = test_client.post(
        "/api/mcp/webhook", content=b"not json", headers={"content-type": "application/json"}
    )
    assert invalid_json.status_code == 400
    assert invalid_json.json()["code"] == "invalid_json"
    assert test_client.post("/api/mcp/webhook", json=["not-an-object"]).status_code == 400


def test_heartbeat_event_reaches_foreground(client) -> None:
    test_client, app = client
    with test_client.websocket_connect("/ws") as ws:
        test_client.portal.call(
            app.state.bus.publish, HeartbeatEvent(summary="vault changed", diff="+1 -0")
        )
        message = ws.receive_json()

    assert message["type"] == "assistant_message"
    assert message["text"] == "handled"
