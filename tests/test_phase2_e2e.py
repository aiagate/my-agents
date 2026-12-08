"""Phase 2 Definition of Done: memory survives sessions, schedules and security."""

import json
import shlex
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import my_agents.memory.consolidation as consolidation_module
from my_agents.bus import HeartbeatEvent, ScheduledTaskEvent
from my_agents.config import Settings
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.memory import (
    NoteDocument,
    NoteFrontMatter,
    VaultAdapter,
    VaultRole,
    parse_note,
    render_note,
)
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import LocalDevSandbox, SandboxMounts


class ScriptedLLM:
    def __init__(self, responses: list[Result[LLMResponse, AppError]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        return self._responses.pop(0)


class MemoryAwareLLM:
    def __init__(self, final_text: str) -> None:
        self._final_text = final_text
        self.calls: list[list[dict[str, Any]]] = []
        self.commands: list[str] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        if len(self.calls) > 1:
            return _final(self._final_text)
        system = messages[0]["content"]
        marker = "## Long-Term Memory Index (MEMORY.md - Read-Only)"
        index = system.split(marker, 1)[1] if marker in system else ""
        command = (
            "uv --version" if "uv" in index and "pip" in index else "python --version"
        )
        self.commands.append(command)
        return _bash(command)


def _response(*tool_calls: ToolCall, text: str = "") -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=text, tool_calls=tool_calls))


def _final(text: str) -> Ok[LLMResponse]:
    return _response(text=text)


def _bash(command: str) -> Ok[LLMResponse]:
    return _response(
        ToolCall(
            id="call-1",
            name="execute_bash",
            arguments={"command": command, "timeout_sec": 30},
        )
    )


def _plan(promotions: list[dict[str, object]]) -> str:
    return json.dumps({"promotions": promotions, "discarded_notes": []})


def _promotion(**overrides: object) -> dict[str, object]:
    promotion: dict[str, object] = {
        "slug": "use-uv",
        "type": "rule",
        "area": "python",
        "title": "Use uv for Python packages (pip is forbidden)",
        "why": "The project standardizes on uv.",
        "how_to_apply": "Run uv add, uv sync and uv run instead of pip.",
        "replaces_id": "",
        "source_notes": ["memo.md"],
    }
    promotion.update(overrides)
    return promotion


def _settings(tmp_path: Path, vault: Path, name: str) -> Settings:
    return Settings(
        workspace_path=tmp_path / f"{name}-workspace",
        db_path=tmp_path / f"{name}.db",
        obsidian_vault_path=vault,
        max_context_tokens=1000,
    )


def _sandbox(settings: Settings) -> LocalDevSandbox:
    return LocalDevSandbox(
        SandboxMounts(
            workspace=settings.workspace_path,
            vault_path=settings.obsidian_vault_path,
        )
    )


def _inbox_note(title: str) -> NoteDocument:
    return NoteDocument(
        frontmatter=NoteFrontMatter(
            id="2025-01-01-inbox",
            type="rule",
            area="git",
            status="unmerged",
            created="2025-01-01",
        ),
        body=f"# {title}\n\n## Why\nBecause.\n\n## How to apply\nAlways.",
    )


def _write_command(path: Path, note: NoteDocument) -> str:
    content = render_note(note)
    return f"cat > {shlex.quote(str(path))} <<'NOTE'\n{content}NOTE"


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _trigger_job(client: TestClient, app: Any, job_id: str) -> None:
    async def trigger() -> None:
        scheduler = app.state.scheduler._scheduler
        assert scheduler is not None
        job = scheduler.get_job(job_id)
        assert job is not None
        await job.func(*job.args)

    portal = client.portal
    assert portal is not None
    portal.call(trigger)


def test_phase2_dod_memory_survives_new_sessions(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    settings1 = _settings(tmp_path, vault, "session1")
    first_title = "Use uv for Python packages (pip is forbidden)"
    inbox_path = vault / "00_inbox" / "memo.md"
    llm1 = ScriptedLLM(
        [_bash(_write_command(inbox_path, _inbox_note(first_title))), _final("noted")]
    )
    light = ScriptedLLM(
        [
            Ok(LLMResponse(content=_plan([_promotion()]), tool_calls=())),
            Ok(
                LLMResponse(
                    content=_plan(
                        [
                            _promotion(
                                slug="allow-force-with-lease",
                                title="Allow force-with-lease on personal branches",
                                replaces_id=f"{date.today().isoformat()}-use-uv",
                                source_notes=["update.md"],
                            )
                        ]
                    ),
                    tool_calls=(),
                )
            ),
        ]
    )
    app1 = create_app(
        settings1,
        llm_client=llm1,
        sandbox=_sandbox(settings1),
        light_llm_client=light,
    )

    with TestClient(app1) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "remember: use uv"})
            assert ws.receive_json()["type"] == "tool_event"
            assert ws.receive_json()["text"] == "noted"

        parsed = parse_note(inbox_path.read_text(encoding="utf-8"), inbox_path)
        assert isinstance(parsed, Ok)
        assert parsed.value.frontmatter.status == "unmerged"

        _trigger_job(client, app1, "daily_consolidation")

        first_id = f"{date.today().isoformat()}-use-uv"
        memory_path = vault / "10_memory" / "rules" / f"{first_id}.md"
        memory = parse_note(memory_path.read_text(encoding="utf-8"), memory_path)
        assert isinstance(memory, Ok)
        assert memory.value.frontmatter.status == "active"
        index = (vault / "MEMORY.md").read_text(encoding="utf-8")
        assert first_id in index
        assert first_title in index
        assert not inbox_path.exists()
        assert (vault / "99_archive" / "memo.md").is_file()
        assert _git(vault, "log", "-1", "--pretty=%s") == (
            "consolidation: daily memory batch"
        )

        schedules = client.get("/api/schedules")
        assert schedules.status_code == 200
        assert {"daily_consolidation", "heartbeat"} <= {
            job["job_id"] for job in schedules.json()
        }
        created_schedule = client.post(
            "/api/schedules",
            json={
                "job_id": "once",
                "prompt": "ping",
                "run_at": "2030-01-01T00:00:00",
            },
        )
        assert created_schedule.status_code == 200
        assert created_schedule.json() == {"job_id": "once"}

    settings2 = _settings(tmp_path, vault, "session2")
    llm2 = MemoryAwareLLM("session two")
    with TestClient(
        create_app(
            settings2,
            llm_client=llm2,
            sandbox=_sandbox(settings2),
            light_llm_client=light,
        )
    ) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "what are my rules?"})
            tool_event = ws.receive_json()
            assert tool_event["type"] == "tool_event"
            assert tool_event["tool"] == "execute_bash"
            assert tool_event["command"] == "uv --version"
            assert ws.receive_json()["text"] == "session two"

        system2 = llm2.calls[0][0]["content"]
        memory_section = system2.split(
            "## Long-Term Memory Index (MEMORY.md - Read-Only)", 1
        )[1]
        assert "uv" in memory_section
        assert "pip" in memory_section
        assert first_title in system2
        assert first_id in system2
        assert llm2.commands == ["uv --version"]
        # The new session has its own workspace and history file.
        assert (tmp_path / "session2-workspace" / "history.json").is_file()
        assert not (tmp_path / "session1-workspace" / "history.json").samefile(
            tmp_path / "session2-workspace" / "history.json"
        )

        session_vault = VaultAdapter(vault, VaultRole.SESSION)
        appended = session_vault.append_inbox(
            "update", _inbox_note("Personal branches may be force-pushed")
        )
        assert isinstance(appended, Ok)

        response = client.post("/api/consolidation/run")
        assert response.status_code == 200
        second_id = f"{date.today().isoformat()}-allow-force-with-lease"
        assert response.json()["promoted_ids"] == [second_id]

        old_path = vault / "10_memory" / "rules" / f"{first_id}.md"
        assert old_path.is_file()
        old = parse_note(old_path.read_text(encoding="utf-8"), old_path)
        assert isinstance(old, Ok)
        assert old.value.frontmatter.status == "replaced"
        assert old.value.frontmatter.replaced_by == second_id
        index = (vault / "MEMORY.md").read_text(encoding="utf-8")
        assert first_id not in index
        assert second_id in index

    settings3 = _settings(tmp_path, vault, "session3")
    llm3 = ScriptedLLM([_final("session three")])
    with TestClient(
        create_app(settings3, llm_client=llm3, sandbox=_sandbox(settings3))
    ) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "latest rules?"})
            assert ws.receive_json()["text"] == "session three"

    system3 = llm3.calls[0][0]["content"]
    assert "Allow force-with-lease on personal branches" in system3
    assert first_title not in system3


def test_scheduled_and_heartbeat_events_run_foreground_turns(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "events")
    llm = ScriptedLLM([_final("scheduled done"), _final("heartbeat done")])

    async def probe() -> Result[str, AppError]:
        return Ok("snapshot")

    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        heartbeat_probe=probe,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        jobs = client.get("/api/schedules")
        assert jobs.status_code == 200
        assert "heartbeat" in {job["job_id"] for job in jobs.json()}
        portal = client.portal
        assert portal is not None
        portal.call(
            app.state.bus.publish,
            ScheduledTaskEvent(job_id="job-1", prompt="check status"),
        )
        scheduled = ws.receive_json()
        assert scheduled["type"] == "assistant_message"
        assert scheduled["text"] == "scheduled done"

        portal.call(
            app.state.bus.publish,
            HeartbeatEvent(summary="disk is full", diff="+0 /"),
        )
        heartbeat = ws.receive_json()
        assert heartbeat["type"] == "assistant_message"
        assert heartbeat["text"] == "heartbeat done"

    assert "[Scheduled Task: job-1]" in llm.calls[0][1]["content"]
    assert "check status" in llm.calls[0][1]["content"]
    assert "[Heartbeat Alert]" in llm.calls[1][-1]["content"]
    assert "Summary: disk is full" in llm.calls[1][-1]["content"]
    assert "+0 /" in llm.calls[1][-1]["content"]


def test_wss_rejects_http_origin(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "security")
    llm = ScriptedLLM([_final("ok")])
    app = create_app(settings, llm_client=llm, sandbox=_sandbox(settings))

    with TestClient(app, base_url="https://testserver") as client:
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect(
                "wss://testserver/ws", headers={"origin": "http://testserver"}
            ):
                pass
        assert rejected.value.code == 1008

        assert (
            client.get("/health", headers={"origin": "http://testserver"}).status_code
            == 403
        )
        assert (
            client.get("/health", headers={"origin": "https://testserver"}).status_code
            == 200
        )

        with client.websocket_connect(
            "wss://testserver/ws", headers={"origin": "https://testserver"}
        ) as ws:
            ws.send_json({"type": "user_message", "text": "same origin"})
            assert ws.receive_json()["text"] == "ok"


def test_missing_memory_index_fails_closed_before_llm(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "missing-index")
    llm = ScriptedLLM([_final("should not run")])
    app = create_app(settings, llm_client=llm, sandbox=_sandbox(settings))

    with TestClient(app) as client:
        (vault / "MEMORY.md").unlink()
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "hello"})
            assert ws.receive_json() == {
                "type": "error",
                "code": "memory_index_missing",
                "message": "MEMORY.md is missing",
            }

    assert llm.calls == []


def test_schedule_api_rejects_builtin_and_duplicate_ids(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "schedules")
    llm = ScriptedLLM([_final("ok")])
    app = create_app(settings, llm_client=llm, sandbox=_sandbox(settings))

    with TestClient(app) as client:
        jobs = client.get("/api/schedules")
        assert jobs.status_code == 200
        assert {"daily_consolidation", "heartbeat"} <= {
            job["job_id"] for job in jobs.json()
        }

        for job_id in ("daily_consolidation", "heartbeat"):
            rejected = client.post(
                "/api/schedules",
                json={"job_id": job_id, "prompt": "hijack", "hour": 4},
            )
            assert rejected.status_code == 409

        created = client.post(
            "/api/schedules",
            json={
                "job_id": "custom-once",
                "prompt": "ping",
                "run_at": "2030-01-01T00:00:00",
            },
        )
        assert created.status_code == 200
        duplicate = client.post(
            "/api/schedules",
            json={
                "job_id": "custom-once",
                "prompt": "ping again",
                "run_at": "2030-01-02T00:00:00",
            },
        )
        assert duplicate.status_code == 409
        assert duplicate.json()["code"] == "job_already_exists"


def test_create_app_rejects_overlapping_workspace_and_vault(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    settings = Settings(
        workspace_path=workspace,
        db_path=tmp_path / "overlap.db",
        obsidian_vault_path=workspace / "vault",
        max_context_tokens=1000,
    )

    with pytest.raises(ValueError):
        create_app(settings)


def test_default_heartbeat_job_monitors_vault_files(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "default-heartbeat")
    llm = ScriptedLLM([_final("heartbeat handled")])
    light = ScriptedLLM(
        [
            Ok(
                LLMResponse(
                    content=json.dumps(
                        {"should_notify": True, "summary": "a handoff appeared"}
                    ),
                    tool_calls=(),
                )
            )
        ]
    )
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        light_llm_client=light,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        _trigger_job(client, app, "heartbeat")
        (vault / "01_handoffs" / "note.md").write_text("# Handoff\n", encoding="utf-8")
        _trigger_job(client, app, "heartbeat")
        message = ws.receive_json()
        assert message["type"] == "assistant_message"
        assert message["text"] == "heartbeat handled"

    assert len(light.calls) == 1
    assert "[Heartbeat Alert]" in llm.calls[0][-1]["content"]
    assert "a handoff appeared" in llm.calls[0][-1]["content"]


def test_pending_consolidation_commit_recovers_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "recover-pending")
    llm = ScriptedLLM([])
    light = ScriptedLLM([Ok(LLMResponse(content=_plan([_promotion()]), tool_calls=()))])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        light_llm_client=light,
    )
    real_git = consolidation_module._git

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    pending_state_path = settings.db_path.with_name(
        f"{settings.db_path.stem}_consolidation_pending.json"
    )

    with TestClient(app) as client:
        appended = VaultAdapter(vault, VaultRole.SESSION).append_inbox(
            "memo", _inbox_note("Use uv for Python packages (pip is forbidden)")
        )
        assert isinstance(appended, Ok)
        monkeypatch.setattr(consolidation_module, "_git", failing_commit)
        failed = client.post("/api/consolidation/run")
        assert failed.status_code == 500
        assert failed.json()["code"] == "vault_git_failed"
        assert pending_state_path.is_file()
        monkeypatch.setattr(consolidation_module, "_git", real_git)
        head_before = _git(vault, "rev-parse", "HEAD")

    restarted = create_app(
        settings,
        llm_client=ScriptedLLM([]),
        sandbox=_sandbox(settings),
    )
    with TestClient(restarted):
        assert not pending_state_path.exists()
        assert _git(vault, "rev-parse", "HEAD") != head_before
        assert _git(vault, "status", "--porcelain") == ""
        assert _git(vault, "log", "-1", "--pretty=%s") == (
            "consolidation: daily memory batch"
        )


def test_startup_commit_pending_does_not_consolidate_new_inbox_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    settings = _settings(tmp_path, vault, "startup-pending")
    light = ScriptedLLM([Ok(LLMResponse(content=_plan([_promotion()]), tool_calls=()))])
    app = create_app(
        settings,
        llm_client=ScriptedLLM([]),
        sandbox=_sandbox(settings),
        light_llm_client=light,
    )
    real_git = consolidation_module._git
    pending_state_path = settings.db_path.with_name(
        f"{settings.db_path.stem}_consolidation_pending.json"
    )

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    with TestClient(app) as client:
        appended = VaultAdapter(vault, VaultRole.SESSION).append_inbox(
            "memo", _inbox_note("Use uv for Python packages (pip is forbidden)")
        )
        assert isinstance(appended, Ok)
        monkeypatch.setattr(consolidation_module, "_git", failing_commit)
        failed = client.post("/api/consolidation/run")
        assert failed.status_code == 500
        assert pending_state_path.is_file()
        monkeypatch.setattr(consolidation_module, "_git", real_git)

        fresh = VaultAdapter(vault, VaultRole.SESSION).append_inbox(
            "fresh", _inbox_note("A new note that must wait")
        )
        assert isinstance(fresh, Ok)

    restarted_light = ScriptedLLM([])
    restarted = create_app(
        settings,
        llm_client=ScriptedLLM([]),
        sandbox=_sandbox(settings),
        light_llm_client=restarted_light,
    )
    with TestClient(restarted):
        assert not pending_state_path.exists()
        assert fresh.value.is_file()
        parsed = parse_note(fresh.value.read_text(encoding="utf-8"), fresh.value)
        assert isinstance(parsed, Ok)
        assert parsed.value.frontmatter.status == "unmerged"
        committed_paths = _git(
            vault, "show", "--pretty=", "--name-only", "HEAD"
        ).splitlines()
        assert "99_archive/memo.md" in committed_paths
        assert "00_inbox/fresh.md" not in committed_paths
        assert "99_archive/fresh.md" not in committed_paths

    assert restarted_light.calls == []


def test_lost_memory_index_is_regenerated_on_restart(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    first = _settings(tmp_path, vault, "recover1")
    inbox_path = vault / "00_inbox" / "memo.md"
    title = "Use uv for Python packages (pip is forbidden)"
    llm1 = ScriptedLLM(
        [_bash(_write_command(inbox_path, _inbox_note(title))), _final("noted")]
    )
    light = ScriptedLLM([Ok(LLMResponse(content=_plan([_promotion()]), tool_calls=()))])
    app1 = create_app(
        first,
        llm_client=llm1,
        sandbox=_sandbox(first),
        light_llm_client=light,
    )
    note_id = f"{date.today().isoformat()}-use-uv"

    with TestClient(app1) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "remember: use uv"})
            assert ws.receive_json()["type"] == "tool_event"
            assert ws.receive_json()["text"] == "noted"
        _trigger_job(client, app1, "daily_consolidation")

    assert note_id in (vault / "MEMORY.md").read_text(encoding="utf-8")
    (vault / "MEMORY.md").unlink()

    second = _settings(tmp_path, vault, "recover2")
    llm2 = ScriptedLLM([_final("rules restored")])
    app2 = create_app(second, llm_client=llm2, sandbox=_sandbox(second))

    with TestClient(app2) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "what are my rules?"})
            assert ws.receive_json()["text"] == "rules restored"

    system = llm2.calls[0][0]["content"]
    assert title in system
    assert note_id in system
    assert note_id in (vault / "MEMORY.md").read_text(encoding="utf-8")
