"""Phase 2 E2E: HTTP surface, chat/tool loop, workers and schedules."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.sandbox import BashSandbox


class FakeLLM:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None):
        self.calls.append(messages)
        if self._responses:
            item = self._responses.pop(0)
            return item(messages) if callable(item) else item
        return LLMResponse("acknowledged", ())


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        cua_auto_approve=True,
    )


def _make_client(tmp_path: Path, llm: FakeLLM | None = None) -> tuple[TestClient, Any, Settings]:
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        llm=llm or FakeLLM(),
        bash_sandbox=BashSandbox(settings.workspace_path),
    )
    return TestClient(app), app, settings


@pytest.fixture
def client(tmp_path: Path) -> Iterator[tuple[TestClient, Any, Settings]]:
    test_client, app, settings = _make_client(tmp_path)
    with test_client:
        yield test_client, app, settings


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get("/api/jobs")
        assert response.status_code == 200
        for job in response.json():
            if job["job_id"] == job_id and job["status"] in {"completed", "failed", "cancelled"}:
                return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


def test_health_and_index(client) -> None:
    test_client, _, _ = client
    assert test_client.get("/health").json() == {"status": "ok"}
    index = test_client.get("/")
    assert index.status_code == 200
    assert "my-agents" in index.text


def test_unknown_host_and_origin_are_allowed(client) -> None:
    test_client, _, _ = client
    response = test_client.get(
        "/health",
        headers={"host": "unexpected.example", "origin": "https://unexpected.example"},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ws_chat_runs_a_bash_tool(tmp_path: Path) -> None:
    tool_call = ToolCall("call-1", "execute_bash", {"command": "echo hi > marker.txt"})
    llm = FakeLLM([LLMResponse("", (tool_call,)), LLMResponse("tool finished", ())])
    test_client, _, settings = _make_client(tmp_path, llm)
    with test_client, test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "make a marker"})
        message = ws.receive_json()

    assert message["type"] == "assistant_message"
    assert message["text"] == "tool finished"
    assert (settings.workspace_path / "marker.txt").read_text().strip() == "hi"
    assert len(llm.calls) == 2


def test_ws_rejects_invalid_payload(client) -> None:
    test_client, _, _ = client
    with test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "   "})
        message = ws.receive_json()
    assert message == {"type": "error", "code": "invalid_payload", "message": "text must be a non-empty string"}


def test_background_worker_is_submitted_and_listed(client) -> None:
    test_client, _, _ = client
    response = test_client.post("/api/jobs", json={"kind": "bash", "prompt": "say hello"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    job = _wait_for_job(test_client, job_id)
    assert job["status"] == "completed"
    assert job["result_summary"] == "acknowledged"
    assert any(item["job_id"] == job_id for item in test_client.get("/api/jobs").json())
    assert test_client.get("/api/jobs", params={"status": "completed"}).json()


def test_job_validation_and_lookup(client) -> None:
    test_client, _, _ = client
    assert test_client.post("/api/jobs", json={"kind": "bash"}).status_code == 400
    assert test_client.post("/api/jobs", json={"kind": "nope", "prompt": "x"}).status_code == 400
    assert test_client.get("/api/jobs/missing").status_code == 404


def test_schedules_register_overwrite_and_delete(client) -> None:
    test_client, _, _ = client
    created = test_client.post(
        "/api/schedules",
        json={"job_id": "daily_consolidation", "hour": 3, "minute": 30, "prompt": "consolidate"},
    )
    assert created.status_code == 201
    assert created.json() == {"job_id": "daily_consolidation"}
    assert "daily_consolidation" in {job["job_id"] for job in test_client.get("/api/schedules").json()}

    # Registering the same id replaces the existing job instead of failing.
    overwritten = test_client.post(
        "/api/schedules",
        json={"job_id": "daily_consolidation", "hour": 4, "minute": 0, "prompt": "consolidate again"},
    )
    assert overwritten.status_code == 201
    schedules = {job["job_id"]: job for job in test_client.get("/api/schedules").json()}
    assert len([key for key in schedules if key == "daily_consolidation"]) == 1
    assert "hour='4'" in schedules["daily_consolidation"]["trigger"]

    # Reserved ids are valid identifiers for custom schedules.
    assert test_client.post(
        "/api/schedules", json={"job_id": "heartbeat", "hour": 5, "minute": 0, "prompt": "beat"}
    ).status_code == 201
    assert "heartbeat" in {job["job_id"] for job in test_client.get("/api/schedules").json()}

    removed = test_client.delete("/api/schedules/daily_consolidation")
    assert removed.status_code == 200
    assert removed.json() == {"job_id": "daily_consolidation", "removed": True}
    assert test_client.delete("/api/schedules/daily_consolidation").status_code == 404


def test_schedule_validation(client) -> None:
    test_client, _, _ = client
    assert test_client.post("/api/schedules", json={"hour": 1, "prompt": "x"}).status_code == 400
    assert test_client.post(
        "/api/schedules", json={"job_id": "a", "hour": 24, "prompt": "x"}
    ).status_code == 400
    assert test_client.post(
        "/api/schedules", json={"job_id": "b", "run_at": "not-a-date", "prompt": "x"}
    ).status_code == 400
    assert test_client.post(
        "/api/schedules", json={"job_id": "c", "run_at": "2030-01-01T00:00:00Z", "prompt": "x"}
    ).status_code == 201
