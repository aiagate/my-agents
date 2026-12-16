"""E2E: CUA approvals, MCP webhooks and heartbeat integration."""

import asyncio
import functools
import hashlib
import hmac
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.agents.harness.prompt import HEARTBEAT_SILENT
from my_agents.config import Settings
from my_agents.events import HeartbeatEvent
from my_agents.execution import CuaResult, CuaRunner
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app

_WEBHOOK_SECRET = "test-webhook-secret"


def _settings(tmp_path: Path, *, webhook_secret: str = "") -> Settings:
    return Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        mcp_webhook_secret=webhook_secret,
    )


def _client(tmp_path: Path, *, webhook_secret: str = "") -> tuple[TestClient, Any]:
    settings = _settings(tmp_path, webhook_secret=webhook_secret)
    app = create_app(
        settings,
        llm=AgentTestModel(custom_output_text="handled", call_tools=[]),
        bash_sandbox=BashSandbox(settings.workspace_path),
    )
    return TestClient(app), app


def _run_cua(app: Any, task_id: str, prompt: str, timeout_sec: int = 5) -> Any:
    return functools.partial(app.state.cua_runner.run, task_id, prompt, timeout_sec=timeout_sec)


def _attach_fake_cua(app: Any, *, auto_approve: bool = False) -> None:
    async def backend(action):
        return CuaResult(output=f"fake CUA: {action.prompt}")

    app.state.cua_runner = CuaRunner(app.state.approvals, backend, auto_approve=auto_approve)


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


def test_cua_auto_approve_backend_runs_without_gate(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path)
    _attach_fake_cua(app, auto_approve=True)
    with test_client:
        result = _portal(test_client).call(_run_cua(app, "t-auto", "click the button"))
        assert result.output == "fake CUA: click the button"
        assert app.state.approvals.pending_requests() == []


def test_cua_confirmation_is_required_by_default(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path)
    _attach_fake_cua(app)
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
    _attach_fake_cua(app)
    assert test_client.get("/api/approvals").json() == []

    run = _portal(test_client).start_task_soon(_run_cua(app, "t-http", "delete a file"))
    request = _wait_for_approval(test_client)
    request_id = request["request_id"]
    assert request["type"] == "approval_request"
    assert request["task_id"] == "t-http"
    assert request["reason"] == ""

    pending = test_client.get("/api/approvals").json()
    assert [item["request_id"] for item in pending] == [request_id]

    response = test_client.post("/api/approvals", json={"request_id": request_id, "approved": True})
    assert response.status_code == 200
    assert response.json() == {"request_id": request_id, "approved": True, "resolved": True}

    assert "delete a file" in run.result(timeout=5).output

    assert test_client.get("/api/approvals").json() == []


def test_approval_validation(client) -> None:
    test_client, _ = client
    assert test_client.post("/api/approvals", json={"approved": True}).status_code == 400
    assert test_client.post("/api/approvals", json={"request_id": "x"}).status_code == 400
    assert test_client.post("/api/approvals", json={"request_id": "missing", "approved": True}).json() == {
        "request_id": "missing",
        "approved": True,
        "resolved": False,
    }


def _wait_for_assistant(client: TestClient) -> str:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        messages = client.get("/ag-ui/threads/main/messages").json()["messages"]
        if messages and messages[-1]["role"] == "assistant":
            return messages[-1]["content"]
        time.sleep(0.02)
    raise AssertionError("no assistant message appeared")


def test_mcp_webhook_reaches_foreground(client) -> None:
    test_client, _ = client
    response = test_client.post(
        "/api/mcp/webhook",
        json={"source": "github", "event": "push", "message": "new commit"},
    )
    assert response.status_code == 202
    assert response.json()["status"] == "accepted"
    assert _wait_for_assistant(test_client) == "handled"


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
        response = test_client.post("/api/mcp/webhook", json={"source": "github", "event": "push"})
    assert response.status_code == 202


def test_mcp_webhook_signature_is_checked_when_secret_is_set(tmp_path: Path) -> None:
    test_client, _ = _client(tmp_path, webhook_secret=_WEBHOOK_SECRET)
    body = b'{"source": "github", "event": "push", "message": "new commit"}'
    digest = hmac.new(_WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()

    with test_client:
        unsigned = test_client.post("/api/mcp/webhook", content=body, headers={"content-type": "application/json"})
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
    _portal(test_client).call(app.state.bus.publish, HeartbeatEvent())
    assert _wait_for_assistant(test_client) == "handled"


@pytest.mark.anyio
async def test_builtin_heartbeat_starts_the_agent_and_stays_quiet_without_changes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = ScriptedModel([reply(HEARTBEAT_SILENT)])
    app = create_app(
        settings,
        llm=llm,
        bash_sandbox=BashSandbox(settings.workspace_path),
    )
    async with app.router.lifespan_context(app):
        callback = app.state.scheduler._callbacks[("builtin", "heartbeat")]
        await callback()
        async with asyncio.timeout(3):
            while not llm.calls or app.state.session.snapshot().busy:
                await asyncio.sleep(0.01)

        assert app.state.history.load() == []
        assert "Scheduler time:" in llm.calls[0][0]["content"]
        assert "periodic heartbeat" in llm.calls[0][0]["content"]


def test_cua_tool_not_exposed_without_driver(tmp_path: Path) -> None:
    test_client, app = _client(tmp_path)
    assert "run_cua" not in app.state.workers.harness.tools().tools
    assert app.state.cua_runner is None


@pytest.mark.anyio
async def test_unconfigured_llm_does_not_register_heartbeat(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    app = create_app(settings, bash_sandbox=BashSandbox(settings.workspace_path))
    async with app.router.lifespan_context(app):
        job_ids = {job.id for job in app.state.scheduler.list_jobs(builtin=True)}
        assert "daily_consolidation" in job_ids
        assert "heartbeat" not in job_ids
