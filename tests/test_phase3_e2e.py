"""Phase 3 E2E: CUA approvals, MCP webhooks and heartbeat integration."""

import functools
import hashlib
import hmac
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

_WEBHOOK_SECRET = "test-webhook-secret"


class FakeLLM:
    def __init__(self, reply: str = "handled") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None):
        self.calls.append(messages)
        return LLMResponse(self.reply, ())


def _settings(
    tmp_path: Path, *, skip_confirmation: bool = False, webhook_secret: str = ""
) -> Settings:
    return Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        dev_disposable=skip_confirmation,
        dev_no_external_accounts=skip_confirmation,
        mcp_webhook_secret=webhook_secret,
    )


def _client(
    tmp_path: Path, *, skip_confirmation: bool = False, webhook_secret: str = ""
) -> tuple[TestClient, Any]:
    settings = _settings(
        tmp_path, skip_confirmation=skip_confirmation, webhook_secret=webhook_secret
    )
    app = create_app(settings, llm=FakeLLM(), bash_sandbox=BashSandbox(settings.workspace_path))
    return TestClient(app), app


def _run_cua(app: Any, task_id: str, prompt: str, timeout_sec: int = 5) -> Any:
    return functools.partial(app.state.cua_runner.run, task_id, prompt, timeout_sec=timeout_sec)


def _portal(test_client: TestClient) -> Any:
    portal = test_client.portal
    assert portal is not None
    return portal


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


def test_cua_confirmation_is_skipped_only_with_both_dev_flags(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path, skip_confirmation=True)
    with test_client:
        result = _portal(test_client).call(_run_cua(app, "t-auto", "click the button"))
        assert "click the button" in result.output
        assert app.state.approvals.pending_requests() == []


def test_cua_confirmation_is_required_by_default(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path)
    assert app.state.cua_runner.auto_approve is False
    with test_client:
        task = _portal(test_client).start_task_soon(_run_cua(app, "t-default", "click"))
        pending = _wait_for_approval(test_client)
        assert pending["task_id"] == "t-default"
        app.state.approvals.cancel_all()
        with pytest.raises(PermissionError):
            task.result(timeout=5)


def test_cua_approval_via_http_api(client) -> None:
    test_client, app = client
    assert test_client.get("/api/approvals").json() == []

    with test_client.websocket_connect("/ws") as ws:
        run = test_client.portal.start_task_soon(_run_cua(app, "t-http", "delete a file"))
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
        run = test_client.portal.start_task_soon(_run_cua(app, "t-ws", "format the disk"))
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
    run = test_client.portal.start_task_soon(_run_cua(app, "t-replay", "step outside"))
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


def test_mcp_webhook_signature_is_optional(tmp_path: Path) -> None:
    test_client, _ = _client(tmp_path)
    with test_client:
        response = test_client.post(
            "/api/mcp/webhook", json={"source": "github", "event": "push"}, timeout=5
        )
    assert response.status_code == 202


def test_mcp_webhook_signature_is_checked_when_secret_is_set(tmp_path: Path) -> None:
    test_client, _ = _client(tmp_path, webhook_secret=_WEBHOOK_SECRET)
    body = b'{"source": "github", "event": "push", "message": "new commit"}'
    digest = hmac.new(_WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()

    with test_client:
        unsigned = test_client.post(
            "/api/mcp/webhook", content=body, headers={"content-type": "application/json"}
        )
        assert unsigned.status_code == 401
        assert unsigned.json()["code"] == "invalid_signature"

        wrong = test_client.post(
            "/api/mcp/webhook",
            content=body,
            headers={"content-type": "application/json", "x-mcp-signature": "0" * 64},
        )
        assert wrong.status_code == 401

        signed = test_client.post(
            "/api/mcp/webhook",
            content=body,
            headers={
                "content-type": "application/json",
                "x-mcp-signature": f"sha256={digest}",
            },
        )
        assert signed.status_code == 202
        assert signed.json()["status"] == "accepted"


def test_heartbeat_event_reaches_foreground(client) -> None:
    test_client, app = client
    with test_client.websocket_connect("/ws") as ws:
        test_client.portal.call(
            app.state.bus.publish, HeartbeatEvent(summary="vault changed", diff="+1 -0")
        )
        message = ws.receive_json()

    assert message["type"] == "assistant_message"
    assert message["text"] == "handled"
