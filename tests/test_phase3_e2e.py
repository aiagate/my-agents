"""Phase 3 Definition of Done: dispatch, MCP events and CuaDriver HITL."""

import asyncio
import hashlib
import hmac
import json
import shlex
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.bus import WorkerCompletedEvent
from my_agents.config import Settings
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.memory import parse_note
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import LocalDevSandbox, SandboxMounts
from my_agents.sessions import BackgroundTaskSpec


class ScriptedLLM:
    def __init__(self, responses: list[Result[LLMResponse, AppError]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []
        self.tools: list[list[dict[str, Any]] | None] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        self.tools.append(tools)
        if not self._responses:
            return Err(AppError("llm_exhausted", "no scripted response left"))
        return self._responses.pop(0)


class GatedWorkerLLM:
    """Hold the first worker LLM call until the test opens the gate."""

    def __init__(self, command: str = "printf 'researched\\n'") -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[dict[str, Any]]] = []
        self.tools: list[list[dict[str, Any]] | None] = []
        self._command = command

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        self.tools.append(tools)
        self.entered.set()
        await self.release.wait()
        if len(self.calls) == 1:
            return _bash(self._command, call_id="bg-call-1")
        return _final("## Findings\nPython 3.13 is available.")


class PromptDispatchLLM:
    """Read the advertised dispatch command and run it exactly as documented."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.tools: list[list[dict[str, Any]] | None] = []
        self.advertised = ""
        self.executed = ""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        self.tools.append(tools)
        if not self.advertised:
            system = str(messages[0]["content"])
            self.advertised = next(
                line for line in system.splitlines() if "--timeout-sec" in line
            )
            self.executed = self.advertised.replace(
                '"<task>"', '"look into Python 3.13"'
            ).replace("<sec>", "60")
            return _bash(self.executed, call_id="fg-call-1")
        if len(self.calls) == 2:
            return _final("調べておきます。")
        return _final("調査が完了しました。")


def _response(*tool_calls: ToolCall, text: str = "") -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=text, tool_calls=tool_calls))


def _final(text: str) -> Ok[LLMResponse]:
    return _response(text=text)


def _bash(command: str, call_id: str = "call-1") -> Ok[LLMResponse]:
    return _response(
        ToolCall(
            id=call_id,
            name="execute_bash",
            arguments={"command": command, "timeout_sec": 30},
        )
    )


def _settings(tmp_path: Path, name: str) -> Settings:
    return Settings(
        workspace_path=tmp_path / f"{name}-workspace",
        db_path=tmp_path / f"{name}.db",
        obsidian_vault_path=tmp_path / f"{name}-vault",
        max_context_tokens=1000,
        max_bash_timeout_sec=60,
    )


def _sandbox(settings: Settings) -> LocalDevSandbox:
    return LocalDevSandbox(
        SandboxMounts(
            workspace=settings.workspace_path,
            vault_path=settings.obsidian_vault_path,
        )
    )


def _tool_names(
    llm: ScriptedLLM | GatedWorkerLLM | PromptDispatchLLM,
) -> list[list[str]]:
    return [[spec["function"]["name"] for spec in (tools or [])] for tools in llm.tools]


def test_phase3_dod_immediate_answer_then_background_result(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "phase3")
    vault = settings.obsidian_vault_path
    foreground = PromptDispatchLLM()
    worker_llm = GatedWorkerLLM()
    app = create_app(
        settings,
        llm_client=foreground,
        sandbox=_sandbox(settings),
        worker_llm_client=worker_llm,
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "調べておいて: Python 3.13"})

        tool_event = ws.receive_json()
        assert tool_event["type"] == "tool_event"
        assert "sessions/dispatch.py" in tool_event["command"]

        immediate = ws.receive_json()
        assert immediate["type"] == "assistant_message"
        assert immediate["text"] == "調べておきます。"

        # The worker is provably parked before its first token.
        portal = client.portal
        assert portal is not None
        portal.call(worker_llm.entered.wait)
        assert not worker_llm.release.is_set()

        portal.call(worker_llm.release.set)

        completed = ws.receive_json()
        assert completed["type"] == "worker_completed"
        assert completed["kind"] == "research"
        assert completed["status"] == "completed"
        assert "Python 3.13" in completed["summary"]
        task_id = completed["task_id"]
        inbox_path = Path(completed["inbox_path"])
        assert inbox_path.is_file()

        final = ws.receive_json()
        assert final["type"] == "assistant_message"
        assert final["text"] == "調査が完了しました。"

    # The system prompt advertised a usable command, and it was run verbatim.
    assert "--kind" in foreground.advertised
    assert "--prompt" in foreground.advertised
    assert "--timeout-sec" in foreground.advertised
    assert "--task" not in foreground.advertised
    assert tool_event["command"] == foreground.executed

    assert _tool_names(foreground) == [["execute_bash"]] * len(foreground.tools)
    assert _tool_names(worker_llm) == [["execute_bash"]] * len(worker_llm.tools)

    notes = sorted((vault / "00_inbox").glob("*.md"))
    assert notes == [inbox_path]
    parsed = parse_note(inbox_path.read_text(encoding="utf-8"), inbox_path)
    assert isinstance(parsed, Ok)
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:12]
    assert parsed.value.frontmatter.status == "unmerged"
    assert parsed.value.frontmatter.source == "worker:research"
    assert parsed.value.frontmatter.id == (
        f"{date.today().isoformat()}-worker-{task_id[:12]}-{digest}"
    )
    assert list((vault / "10_memory").rglob("*.md")) == []

    with sqlite3.connect(settings.db_path) as connection:
        row = connection.execute(
            "SELECT status, inbox_path FROM jobs WHERE job_id = ?", (task_id,)
        ).fetchone()
    assert row == ("completed", str(inbox_path))

    history = json.loads(
        (settings.workspace_path / "history.json").read_text(encoding="utf-8")
    )
    tool_content = next(
        message["content"] for message in history if message["role"] == "tool"
    )
    assert f"[background_dispatched: {task_id}]" in tool_content
    assert "running asynchronously" in tool_content


def test_mcp_webhook_requires_signature_and_reaches_foreground(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "mcp")
    llm = ScriptedLLM([_final("MCP 通知を受け取りました。")])
    secret = "whsec_phase3"
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        mcp_webhook_secret=secret,
        enable_scheduler=False,
    )
    payload: dict[str, Any] = {
        "source": "calendar",
        "event_name": "event_created",
        "summary": "New meeting",
        "data": {"id": "abc"},
    }
    raw = json.dumps(payload).encode()
    digest = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        rejected = client.post(
            "/mcp/events",
            content=raw,
            headers={
                "x-mcp-signature": "sha256=deadbeef",
                "content-type": "application/json",
            },
        )
        assert rejected.status_code == 401
        assert rejected.json()["code"] == "invalid_signature"

        bad_json = client.post(
            "/mcp/events",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
        assert bad_json.status_code == 400

        too_large = client.post(
            "/mcp/events",
            content=b"x" * 1_048_577,
            headers={"content-type": "application/json"},
        )
        assert too_large.status_code == 413

        accepted = client.post(
            "/mcp/events",
            content=raw,
            headers={
                "x-mcp-signature": f"sha256={digest}",
                "content-type": "application/json",
            },
        )
        assert accepted.status_code == 202
        assert accepted.json()["status"] == "accepted"

        notification = ws.receive_json()
        assert notification["type"] == "mcp_notification"
        assert notification["source"] == "calendar"
        assert notification["event_name"] == "event_created"
        assert notification["payload"] == {"id": "abc"}

        answer = ws.receive_json()
        assert answer["type"] == "assistant_message"
        assert answer["text"] == "MCP 通知を受け取りました。"

    # Only the signed event reached the foreground.
    assert len(llm.calls) == 1


def test_mcp_events_rejects_chunked_body_over_one_mib_immediately(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, "mcp-chunked")
    llm = ScriptedLLM([])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        enable_scheduler=False,
    )
    chunk = b"x" * 65536
    pulls = 0
    statuses: list[int] = []

    async def receive() -> dict[str, Any]:
        nonlocal pulls
        pulls += 1
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": pulls < 64,
        }

    async def send(message: Any) -> None:
        if message["type"] == "http.response.start":
            statuses.append(int(message["status"]))

    async def call_app() -> None:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/mcp/events",
            "raw_path": b"/mcp/events",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)

    with TestClient(app) as client:
        portal = client.portal
        assert portal is not None
        portal.call(call_app)

    # No Content-Length was sent; the body is a chunked stream that never completes.
    assert statuses == [413]
    assert pulls == 17
    assert llm.calls == []


class _FakeProc:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.returncode = 0
        self.stdout = _stream(stdout)
        self.stderr = _stream(stderr)
        self.killed = False

    async def wait(self) -> int:
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def _stream(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    spawns: list[tuple[str, ...]] = []
    real_spawn = asyncio.create_subprocess_exec

    async def fake_spawn(*argv: str, **kwargs: Any) -> Any:
        if not argv or argv[0] != "docker":
            return await real_spawn(*argv, **kwargs)
        spawns.append(argv)
        return _FakeProc(stdout=b"clicked\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    return spawns


def _spawn_cua(client: TestClient, app: Any, task_id: str) -> Result[str, AppError]:
    async def spawn() -> Result[str, AppError]:
        return await app.state.workers.spawn(
            BackgroundTaskSpec(
                task_id=task_id,
                kind="cua",
                prompt="submit the form",
                timeout_sec=30,
                metadata={
                    "action": "click",
                    "target": "submit",
                    "safety_decision": "require_confirmation",
                    "reason": "financial action",
                },
            )
        )

    portal = client.portal
    assert portal is not None
    return portal.call(spawn)


def test_cua_approval_reaches_ws_while_foreground_is_busy(
    tmp_path: Path, fake_docker: list[tuple[str, ...]]
) -> None:
    settings = _settings(tmp_path, "cua-busy")
    gate = tmp_path / "gate"
    started = tmp_path / "started"
    command = (
        f"touch {shlex.quote(str(started))}; "
        f"while [ ! -f {shlex.quote(str(gate))} ]; do sleep 0.05; done; "
        "echo released"
    )
    llm = ScriptedLLM(
        [_bash(command), _final("foreground done"), _final("worker done")]
    )
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "run the long job"})
        deadline = time.monotonic() + 5
        while not started.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)

        spawned = _spawn_cua(client, app, "cua-busy")
        assert isinstance(spawned, Ok)

        # The foreground is still parked in bash, yet the request arrives.
        request = ws.receive_json()
        assert request["type"] == "approval_request"
        assert request["task_id"] == "cua-busy"
        assert not gate.exists()

        ws.send_json(
            {
                "type": "approval_response",
                "request_id": request["request_id"],
                "approved": True,
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "approval_ack"
        gate.touch()

        messages: list[dict[str, Any]] = []
        while True:
            message = ws.receive_json()
            messages.append(message)
            if (
                message.get("type") == "assistant_message"
                and message.get("text") == "worker done"
            ):
                break

    assert any(message.get("type") == "worker_completed" for message in messages)
    assert any(message.get("type") == "tool_event" for message in messages)
    assert len(fake_docker) == 1


def test_cua_hitl_approval_runs_container_and_completes(
    tmp_path: Path, fake_docker: list[tuple[str, ...]]
) -> None:
    settings = _settings(tmp_path, "cua-ok")
    llm = ScriptedLLM([_final("CUA 完了しました。")])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        spawned = _spawn_cua(client, app, "cua-ok")
        assert isinstance(spawned, Ok)

        request = ws.receive_json()
        assert request["type"] == "approval_request"
        assert request["task_id"] == "cua-ok"
        assert request["action_summary"] == "click: submit"
        assert request["reason"] == "financial action"

        ws.send_json(
            {
                "type": "approval_response",
                "request_id": request["request_id"],
                "approved": True,
            }
        )
        ack = ws.receive_json()
        assert ack == {
            "type": "approval_ack",
            "request_id": request["request_id"],
            "approved": True,
            "resolved": True,
        }

        completed = ws.receive_json()
        assert completed["type"] == "worker_completed"
        assert completed["task_id"] == "cua-ok"
        assert completed["kind"] == "cua"
        assert completed["status"] == "completed"

        final = ws.receive_json()
        assert final["type"] == "assistant_message"
        assert final["text"] == "CUA 完了しました。"

    run_calls = [argv for argv in fake_docker if argv[:3] == ("docker", "run", "--rm")]
    assert len(run_calls) == 1
    assert "--runtime=runsc" in run_calls[0]
    assert "DISPLAY=:99" in run_calls[0]

    notes = sorted((settings.obsidian_vault_path / "00_inbox").glob("*.md"))
    assert len(notes) == 1
    parsed = parse_note(notes[0].read_text(encoding="utf-8"), notes[0])
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "unmerged"
    assert parsed.value.frontmatter.source == "worker:cua"

    with sqlite3.connect(settings.db_path) as connection:
        result = connection.execute(
            "SELECT status FROM jobs WHERE job_id = 'cua-ok'"
        ).fetchone()
    assert result == ("completed",)


def test_cua_hitl_denial_skips_container_and_fails(
    tmp_path: Path, fake_docker: list[tuple[str, ...]]
) -> None:
    settings = _settings(tmp_path, "cua-deny")
    llm = ScriptedLLM([_final("拒否しました。")])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            spawned = _spawn_cua(client, app, "cua-deny")
            assert isinstance(spawned, Ok)

            request = ws.receive_json()
            assert request["type"] == "approval_request"

            ws.send_json(
                {
                    "type": "approval_response",
                    "request_id": request["request_id"],
                    "approved": False,
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "approval_ack"
            assert ack["approved"] is False
            assert ack["resolved"] is True

            completed = ws.receive_json()
            assert completed["type"] == "worker_completed"
            assert completed["status"] == "failed"
            assert "cua_denied" in completed["summary"]

            final = ws.receive_json()
            assert final["type"] == "assistant_message"
            assert final["text"] == "拒否しました。"

    assert fake_docker == []
    assert list((settings.obsidian_vault_path / "00_inbox").glob("*.md")) == []
    with sqlite3.connect(settings.db_path) as connection:
        result = connection.execute(
            "SELECT status FROM jobs WHERE job_id = 'cua-deny'"
        ).fetchone()
    assert result == ("failed",)


def test_pending_approval_is_resent_to_late_websocket(
    tmp_path: Path, fake_docker: list[tuple[str, ...]]
) -> None:
    settings = _settings(tmp_path, "cua-late")
    llm = ScriptedLLM([_final("承認を反映しました。")])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_sandbox(settings),
        enable_scheduler=False,
    )

    with TestClient(app) as client:
        spawned = _spawn_cua(client, app, "cua-late")
        assert isinstance(spawned, Ok)
        portal = client.portal
        assert portal is not None

        async def pending() -> int:
            return len(app.state.approvals.pending_requests())

        deadline = time.monotonic() + 5
        while portal.call(pending) == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)

        # The request happened before this socket existed; connect and receive it.
        with client.websocket_connect("/ws") as ws:
            request = ws.receive_json()
            assert request["type"] == "approval_request"
            assert request["task_id"] == "cua-late"
            assert request["action_summary"] == "click: submit"

            ws.send_json(
                {
                    "type": "approval_response",
                    "request_id": request["request_id"],
                    "approved": True,
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "approval_ack"
            assert ack["request_id"] == request["request_id"]
            assert ack["resolved"] is True

            completed = ws.receive_json()
            assert completed["type"] == "worker_completed"
            assert completed["task_id"] == "cua-late"
            assert completed["status"] == "completed"

            final = ws.receive_json()
            assert final["type"] == "assistant_message"
            assert final["text"] == "承認を反映しました。"

    assert len(fake_docker) == 1


class _ContainerPathSandbox(LocalDevSandbox):
    @property
    def agent_vault_path(self) -> Path:
        return Path("/vault")


def test_worker_completed_prompt_translates_inbox_path_for_container(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, "container-path")
    llm = ScriptedLLM([_final("確認しました。")])
    app = create_app(
        settings,
        llm_client=llm,
        sandbox=_ContainerPathSandbox(
            SandboxMounts(
                workspace=settings.workspace_path,
                vault_path=settings.obsidian_vault_path,
            )
        ),
        enable_scheduler=False,
    )
    host_inbox = settings.obsidian_vault_path / "00_inbox" / "2026-12-08-note.md"

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        portal = client.portal
        assert portal is not None

        async def publish() -> None:
            await app.state.bus.publish(
                WorkerCompletedEvent(
                    task_id="task-1",
                    kind="research",
                    status="completed",
                    summary="found it",
                    inbox_path=str(host_inbox),
                )
            )

        portal.call(publish)
        completed = ws.receive_json()
        assert completed["type"] == "worker_completed"
        assert completed["inbox_path"] == str(host_inbox)

        answer = ws.receive_json()
        assert answer["type"] == "assistant_message"

    user_prompt = str(llm.calls[0][1]["content"])
    assert "Inbox: /vault/00_inbox/2026-12-08-note.md" in user_prompt
    assert str(host_inbox) not in user_prompt
