"""E2E: HTTP surface, workers and schedules."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.config import Settings
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
    )


def _make_client(tmp_path: Path, llm: AgentTestModel | None = None) -> tuple[TestClient, Any, Settings]:
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        llm=llm or AgentTestModel(custom_output_text="acknowledged", call_tools=[]),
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
    index = test_client.get("/", follow_redirects=False)
    assert index.status_code == 307
    assert index.headers["location"] == "/pwa/"


def test_unknown_host_and_origin_are_rejected(client) -> None:
    test_client, _, _ = client
    response = test_client.get(
        "/health",
        headers={"host": "unexpected.example", "origin": "https://unexpected.example"},
    )
    assert response.status_code == 403
    assert response.json() == {"code": "forbidden", "message": "host or origin is not allowed"}

    # Requests from the loopback UI keep working.
    assert test_client.get("/health", headers={"host": "127.0.0.1:8000"}).status_code == 200


def test_insecure_host_origin_flag_only_relaxes_that_check(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings = settings.model_copy(update={"dev_allow_insecure_host_origin": True})
    app = create_app(
        settings,
        llm=AgentTestModel(custom_output_text="acknowledged", call_tools=[]),
        bash_sandbox=BashSandbox(settings.workspace_path),
    )

    with TestClient(app) as test_client:
        response = test_client.get("/health", headers={"host": "unexpected.example"})

    assert response.status_code == 200


def test_background_worker_is_submitted_and_listed(client) -> None:
    test_client, _, _ = client
    response = test_client.post("/api/jobs", json={"kind": "general", "prompt": "say hello", "task_id": "chosen"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    assert job_id == "chosen"
    assert response.json()["kind"] == "general"
    assert "metadata" not in response.json()["payload"]
    job = _wait_for_job(test_client, job_id)
    assert job["status"] == "completed"
    assert job["result_summary"] == "acknowledged"
    assert any(item["job_id"] == job_id for item in test_client.get("/api/jobs").json())
    assert test_client.get("/api/jobs", params={"status": "completed"}).json()


def test_job_validation_and_lookup(client) -> None:
    test_client, _, _ = client
    assert test_client.post("/api/jobs", json={"kind": "general"}).status_code == 400
    assert test_client.post("/api/jobs", json={"kind": "nope", "prompt": "x"}).status_code == 400
    assert test_client.get("/api/jobs/missing").status_code == 404
    for legacy in ("bash", "research"):
        assert test_client.post("/api/jobs", json={"kind": legacy, "prompt": "x"}).status_code == 400
    invalid = test_client.post("/api/jobs", json={"kind": "general", "prompt": "x", "metadata": {"x": 1}})
    assert invalid.status_code == 400


def test_job_timeout_has_no_fixed_ceiling(client) -> None:
    test_client, _, _ = client
    # Any positive integer is accepted: no per-job upper bound.
    accepted = test_client.post("/api/jobs", json={"kind": "general", "prompt": "long", "timeout_sec": 86_400 * 30})
    assert accepted.status_code == 202
    assert accepted.json()["payload"]["timeout_sec"] == 86_400 * 30

    for bad in (0, -1, True, "60"):
        rejected = test_client.post("/api/jobs", json={"kind": "general", "prompt": "x", "timeout_sec": bad})
        assert rejected.status_code == 400
        assert rejected.json()["code"] == "invalid_job"

    # CUA jobs must carry their per-call timeout.
    assert test_client.post("/api/jobs", json={"kind": "cua", "prompt": "click"}).status_code == 400


def test_user_schedules_survive_a_restart_with_builtins(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    def open_client() -> TestClient:
        app = create_app(
            settings,
            llm=AgentTestModel(custom_output_text="acknowledged", call_tools=[]),
            bash_sandbox=BashSandbox(settings.workspace_path),
        )
        return TestClient(app)

    with open_client() as first:
        for job_id, minute in (("daily_consolidation", 30), ("heartbeat", 15)):
            assert first.post(
                "/api/schedules",
                json={"job_id": job_id, "hour": 6, "minute": minute, "prompt": "mine"},
            ).json() == {"job_id": job_id}
        before = {job["job_id"]: job["trigger"] for job in first.get("/api/schedules").json() if not job["builtin"]}
    assert set(before) == {"daily_consolidation", "heartbeat"}

    # Startup re-registers the built-ins; stored user jobs keep their triggers.
    with open_client() as second:
        schedules = second.get("/api/schedules").json()
        assert {job["job_id"] for job in schedules if job["builtin"]} == {
            "daily_consolidation",
            "heartbeat",
        }
        after = {job["job_id"]: job["trigger"] for job in schedules if not job["builtin"]}
        assert after == before


def test_schedules_register_overwrite_and_delete(client) -> None:
    test_client, _, _ = client
    created = test_client.post(
        "/api/schedules",
        json={"job_id": "custom", "hour": 7, "minute": 15, "prompt": "poll"},
    )
    assert created.status_code == 201
    assert created.json() == {"job_id": "custom"}
    assert "custom" in {job["job_id"] for job in test_client.get("/api/schedules").json()}

    # Registering the same id replaces the existing job instead of failing.
    overwritten = test_client.post(
        "/api/schedules",
        json={"job_id": "custom", "hour": 8, "minute": 0, "prompt": "poll again"},
    )
    assert overwritten.status_code == 201
    schedules = {job["job_id"]: job for job in test_client.get("/api/schedules").json()}
    assert "hour='8'" in schedules["custom"]["trigger"]
    assert schedules["custom"]["builtin"] is False

    removed = test_client.delete("/api/schedules", params={"job_id": "custom"})
    assert removed.status_code == 200
    assert removed.json() == {"job_id": "custom", "removed": True}
    assert test_client.delete("/api/schedules", params={"job_id": "custom"}).status_code == 404


@pytest.mark.parametrize("job_id", ["12/15 朝 ?#%", ".", "..", "heartbeat"])
def test_delete_schedule_by_query_preserves_the_exact_id_and_builtins(client, job_id: str) -> None:
    test_client, _, _ = client
    path = "/api/schedules"
    before = {job["job_id"] for job in test_client.get(path).json() if job["builtin"]}
    assert test_client.post(path, json={"job_id": job_id, "hour": 7, "prompt": "test"}).status_code == 201
    assert test_client.delete(path, params={"job_id": job_id}).json() == {"job_id": job_id, "removed": True}
    assert test_client.delete(path, params={"job_id": job_id}).status_code == 404
    remaining = test_client.get(path).json()
    assert all(job["builtin"] for job in remaining)
    assert {job["job_id"] for job in remaining} == before


def test_schedules_cannot_replace_or_delete_built_in_jobs(client) -> None:
    test_client, app, _ = client
    before = test_client.get("/api/schedules").json()
    builtin_before = {job["job_id"]: job for job in before if job["builtin"]}
    assert set(builtin_before) == {"daily_consolidation", "heartbeat"}

    # A user job may keep the name and its plain id; it lands in the user store.
    created = test_client.post(
        "/api/schedules",
        json={"job_id": "daily_consolidation", "hour": 3, "minute": 30, "prompt": "consolidate"},
    )
    assert created.status_code == 201
    assert created.json() == {"job_id": "daily_consolidation"}
    assert test_client.post(
        "/api/schedules", json={"job_id": "heartbeat", "hour": 5, "minute": 0, "prompt": "beat"}
    ).json() == {"job_id": "heartbeat"}

    schedules = test_client.get("/api/schedules").json()
    builtin_after = {job["job_id"]: job for job in schedules if job["builtin"]}
    assert {job_id: job["trigger"] for job_id, job in builtin_after.items()} == {
        job_id: job["trigger"] for job_id, job in builtin_before.items()
    }
    user_jobs = {job["job_id"]: job for job in schedules if not job["builtin"]}
    assert set(user_jobs) == {"daily_consolidation", "heartbeat"}
    assert "hour='3'" in user_jobs["daily_consolidation"]["trigger"]

    # Deleting by the plain name drops the user job only.
    assert test_client.delete("/api/schedules", params={"job_id": "daily_consolidation"}).json() == {
        "job_id": "daily_consolidation",
        "removed": True,
    }
    assert test_client.delete("/api/schedules", params={"job_id": "daily_consolidation"}).status_code == 404
    assert test_client.delete("/api/schedules", params={"job_id": "heartbeat"}).status_code == 200
    remaining = test_client.get("/api/schedules").json()
    assert {job["job_id"] for job in remaining} == {"daily_consolidation", "heartbeat"}
    assert all(job["builtin"] for job in remaining)
    # The built-in jobs are still wired to their callbacks, not to a prompt.
    for job in app.state.scheduler.list_jobs(builtin=True):
        assert job.args[4] is True


def test_schedule_validation(client) -> None:
    test_client, _, _ = client
    assert test_client.post("/api/schedules", json={"hour": 1, "prompt": "x"}).status_code == 400
    assert test_client.post("/api/schedules", json={"job_id": "a", "hour": 24, "prompt": "x"}).status_code == 400
    assert (
        test_client.post("/api/schedules", json={"job_id": "b", "run_at": "not-a-date", "prompt": "x"}).status_code
        == 400
    )
    assert (
        test_client.post(
            "/api/schedules", json={"job_id": "c", "run_at": "2030-01-01T00:00:00Z", "prompt": "x"}
        ).status_code
        == 201
    )
