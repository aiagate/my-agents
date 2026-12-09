"""Phase 1 end-to-end: single WebSocket, thin harness turn, self-pruned history."""

import asyncio
import copy
import json
import logging
import re
import shlex
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from my_agents.bus import EventBus, UserMessageEvent
from my_agents.config import Settings
from my_agents.harness import validate_chat_history
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import ConnectionManager, create_app
from my_agents.memory import init_vault
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import (
    DockerGVisorSandbox,
    LocalDevSandbox,
    SandboxMounts,
)
from my_agents.sessions import ForegroundSession


class ScriptedLLM:
    def __init__(self, responses: Sequence[Result[LLMResponse, AppError]]) -> None:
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
        # The session must never send a broken tool-call/result pair.
        assert isinstance(validate_chat_history(messages[1:]), Ok)
        self.calls.append(copy.deepcopy(messages))
        self.tools.append(tools)
        return self._responses.pop(0)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "bus.db",
        obsidian_vault_path=tmp_path / "vault",
        max_context_tokens=1000,
        input_cost_per_1m=1.0,
        output_cost_per_1m=2.0,
    )


def _client(tmp_path: Path, llm: ScriptedLLM) -> TestClient:
    settings = _settings(tmp_path)
    sandbox = LocalDevSandbox(SandboxMounts(workspace=settings.workspace_path))
    return TestClient(create_app(settings, llm_client=llm, sandbox=sandbox))


async def _ignore(_payload: dict[str, Any]) -> None:
    return None


def _response(*tool_calls: ToolCall, text: str = "") -> Ok[LLMResponse]:
    return Ok(
        LLMResponse(
            content=text,
            tool_calls=tool_calls,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
    )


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


def _prune_command() -> str:
    # The model's own pruning: shorten oversized tool output, never break pairs.
    script = (
        "import json\n"
        "p = 'history.json'\n"
        "msgs = json.load(open(p))\n"
        "for m in msgs:\n"
        "    c = m.get('content')\n"
        "    if m.get('role') == 'tool' and isinstance(c, str) and len(c) > 1000:\n"
        "        m['content'] = c[:1000]\n"
        "open(p, 'w').write(json.dumps(msgs))\n"
    )
    return f"{shlex.quote(sys.executable)} - <<'PY'\n{script}PY"


def _break_pair_command() -> str:
    # The model's own (buggy) edit: drop a result but keep its tool_calls.
    script = (
        "import json\n"
        "p = 'history.json'\n"
        "msgs = json.load(open(p))\n"
        "msgs = [\n"
        "    m\n"
        "    for m in msgs\n"
        "    if not (m.get('role') == 'tool' and m.get('tool_call_id') == 'call-1')\n"
        "]\n"
        "open(p, 'w').write(json.dumps(msgs))\n"
    )
    return f"{shlex.quote(sys.executable)} - <<'PY'\n{script}PY"


def _tool_stdouts(messages: list[dict[str, Any]]) -> list[str]:
    stdouts: list[str] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, str):
            continue
        try:
            output = json.loads(content)
        except ValueError:
            continue
        if isinstance(output, dict) and isinstance(output.get("stdout"), str):
            stdouts.append(output["stdout"])
    return stdouts


def test_health_and_chat_page(tmp_path: Path) -> None:
    with _client(tmp_path, ScriptedLLM([])) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        page = client.get("/")
        assert page.status_code == 200
        assert 'new WebSocket(scheme + "//" + location.host + "/ws")' in page.text
        assert 'JSON.stringify({ type: "user_message", text: text })' in page.text


def test_foreground_completes_after_twenty_one_bash_calls(tmp_path: Path) -> None:
    llm = ScriptedLLM([_bash("true", str(i)) for i in range(21)] + [_final("done")])
    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "run all steps"})
        for _ in range(21):
            assert ws.receive_json()["type"] == "tool_event"
        assert ws.receive_json()["text"] == "done"


def test_chat_round_trip_runs_bash_and_reports_meter(tmp_path: Path) -> None:
    llm = ScriptedLLM([_bash("printf 'hi\\n'"), _final("done")])
    history_path = tmp_path / "workspace" / "history.json"

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "say hi"})
        tool_event = ws.receive_json()
        assert tool_event == {
            "type": "tool_event",
            "tool": "execute_bash",
            "command": "printf 'hi\\n'",
            "exit_code": 0,
            "timed_out": False,
            "ok": True,
        }
        final = ws.receive_json()
        assert final["type"] == "assistant_message"
        assert final["text"] == "done"
        assert re.fullmatch(
            r"Context: 15/1000 tokens \| Cost: \$0\.0000 \| Elapsed: \d+\.\d+s",
            final["meter"],
        )

    assert len(llm.calls) == 2
    assert len(llm.tools) == 2
    for tools in llm.tools:
        assert tools is not None
        assert [spec["function"]["name"] for spec in tools] == ["execute_bash"]
    assert llm.calls[0][0]["role"] == "system"
    assert "execute_bash(command, timeout_sec)" in llm.calls[0][0]["content"]

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert history[0]["content"].startswith("[Context: 0/1000 tokens")
    assert history[0]["content"].endswith("say hi")
    assert history[1]["tool_calls"] == [
        {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "execute_bash",
                "arguments": json.dumps(
                    {"command": "printf 'hi\\n'", "timeout_sec": 30}
                ),
            },
        }
    ]
    assert history[2]["tool_call_id"] == "call-1"
    assert json.loads(history[2]["content"])["stdout"] == "hi\n"
    assert history[3] == {"role": "assistant", "content": "done"}


def test_later_turns_send_the_history_the_model_itself_pruned(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            _bash("seq 1 300"),
            _final("turn one done"),
            _bash(_prune_command(), call_id="call-prune"),
            _final("turn two done"),
            _final("turn three done"),
        ]
    )
    history_path = tmp_path / "workspace" / "history.json"

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "turn one"})
        assert ws.receive_json()["ok"] is True
        assert ws.receive_json()["text"] == "turn one done"

        bulky_stdout = next(
            json.loads(message["content"])["stdout"]
            for message in json.loads(history_path.read_text(encoding="utf-8"))
            if message["role"] == "tool"
        )
        assert bulky_stdout.count("\n") == 300

        ws.send_json({"type": "user_message", "text": "turn two"})
        assert ws.receive_json()["tool"] == "execute_bash"
        assert ws.receive_json()["text"] == "turn two done"

        # Turn 2's first call still saw the bulky output; after execute_bash
        # pruned the file, the very next call saw the model's edit, no summary.
        assert bulky_stdout in _tool_stdouts(llm.calls[2])
        assert bulky_stdout not in _tool_stdouts(llm.calls[3])
        assert bulky_stdout not in _tool_stdouts(
            json.loads(history_path.read_text(encoding="utf-8"))
        )
        assert (
            llm.calls[3][1:]
            == json.loads(history_path.read_text(encoding="utf-8"))[:-1]
        )

        ws.send_json({"type": "user_message", "text": "turn three"})
        assert ws.receive_json()["text"] == "turn three done"

        assert bulky_stdout not in _tool_stdouts(llm.calls[4])
        assert any(
            message.get("content") == "turn two done" for message in llm.calls[4]
        )
        assert len(llm.calls) == 5


def test_llm_error_is_reported_and_the_session_continues(tmp_path: Path) -> None:
    llm = ScriptedLLM([Err(AppError("llm_http_error", "boom")), _final("recovered")])

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "first"})
        assert ws.receive_json() == {
            "type": "error",
            "code": "llm_http_error",
            "message": "boom",
        }
        ws.send_json({"type": "user_message", "text": "second"})
        final = ws.receive_json()
        assert final["type"] == "assistant_message"
        assert final["text"] == "recovered"
        assert final["meter"].startswith("Context: 15/1000 tokens")


def test_unknown_tool_reports_failure_and_the_session_continues(
    tmp_path: Path,
) -> None:
    llm = ScriptedLLM(
        [
            _response(ToolCall(id="call-x", name="read_file", arguments={"path": "a"})),
            _final("done after bad tool"),
        ]
    )
    history_path = tmp_path / "workspace" / "history.json"

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "read a file"})
        assert ws.receive_json() == {
            "type": "tool_event",
            "tool": "read_file",
            "command": "",
            "exit_code": None,
            "timed_out": False,
            "ok": False,
        }
        assert ws.receive_json()["text"] == "done after bad tool"

    tool_message = json.loads(history_path.read_text(encoding="utf-8"))[2]
    assert tool_message["role"] == "tool"
    assert tool_message["content"].startswith("unknown_tool:")


def test_invalid_ws_payloads_keep_the_connection_open(tmp_path: Path) -> None:
    llm = ScriptedLLM([_final("ok")])

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_text("not json")
        assert ws.receive_json()["code"] == "invalid_payload"

        ws.send_json({"type": "nope", "text": "hi"})
        assert ws.receive_json()["code"] == "unknown_type"

        ws.send_json({"type": "user_message", "text": "   "})
        assert ws.receive_json()["code"] == "empty_text"

        ws.send_json({"type": "user_message", "text": "still alive"})
        assert ws.receive_json()["text"] == "ok"


def test_corrupted_history_notifies_and_recovers_from_backup(tmp_path: Path) -> None:
    llm = ScriptedLLM([_final("first"), _final("second")])
    history_path = tmp_path / "workspace" / "history.json"

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "hello"})
        assert ws.receive_json()["text"] == "first"

        history_path.write_text("{ not json", encoding="utf-8")
        ws.send_json({"type": "user_message", "text": "again"})
        notice = ws.receive_json()
        assert notice["type"] == "error"
        assert notice["code"] == "history_corrupted"
        assert ws.receive_json()["text"] == "second"

    recovered = json.loads(history_path.read_text(encoding="utf-8"))
    assert [message["role"] for message in recovered] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_gvisor_prompt_uses_agent_visible_paths(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = ScriptedLLM([_final("ok")])
    sandbox = DockerGVisorSandbox(
        SandboxMounts(
            workspace=settings.workspace_path,
            vault_path=settings.obsidian_vault_path,
        )
    )

    with TestClient(create_app(settings, llm_client=llm, sandbox=sandbox)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "where am I"})
            assert ws.receive_json()["text"] == "ok"

    system = llm.calls[0][0]["content"]
    assert "Workspace: /workspace" in system
    assert "History file: /workspace/history.json" in system
    assert "Obsidian Vault: /vault" in system


def test_history_backup_moves_outside_workspace_when_db_is_inside(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    settings = Settings(
        workspace_path=workspace,
        db_path=workspace / "data" / "bus.db",
        obsidian_vault_path=tmp_path / "vault",
    )
    sandbox = LocalDevSandbox(SandboxMounts(workspace=workspace))
    session = ForegroundSession(
        settings, cast(Any, None), ScriptedLLM([]), sandbox, _ignore
    )

    backup = session._history.backup_path.resolve()

    assert not backup.is_relative_to(workspace.resolve())
    assert backup == (tmp_path / ".workspace_history.json.bak").resolve()


def test_meter_updates_between_tool_rounds(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            _bash("printf 'one\\n'", call_id="call-1"),
            _bash("printf 'two\\n'", call_id="call-2"),
            _final("done"),
        ]
    )

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "two rounds"})
        assert ws.receive_json()["tool"] == "execute_bash"
        assert ws.receive_json()["tool"] == "execute_bash"
        assert ws.receive_json()["text"] == "done"

    assert "Current Turn Meter: Context: 0/1000 tokens" in llm.calls[0][0]["content"]
    assert "Current Turn Meter: Context: 15/1000 tokens" in llm.calls[1][0]["content"]


def test_broken_tool_pair_is_restored_before_next_llm_request(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            _bash("printf 'kept\\n'", call_id="call-1"),
            _bash(_break_pair_command(), call_id="call-2"),
            _final("recovered"),
        ]
    )
    history_path = tmp_path / "workspace" / "history.json"

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "break the pair"})
        assert ws.receive_json()["tool"] == "execute_bash"
        assert ws.receive_json()["tool"] == "execute_bash"
        notice = ws.receive_json()
        assert notice["type"] == "error"
        assert notice["code"] == "history_invalid_pairs"
        assert ws.receive_json()["text"] == "recovered"

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert history[1]["tool_calls"][0]["id"] == "call-1"
    assert history[2]["tool_call_id"] == "call-1"


def test_ws_rejects_cross_origin_and_accepts_matching_origin(tmp_path: Path) -> None:
    llm = ScriptedLLM([_final("ok")])

    with _client(tmp_path, llm) as client:
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect(
                "/ws", headers={"origin": "https://evil.example"}
            ):
                pass
        assert rejected.value.code == 1008

        with client.websocket_connect(
            "/ws", headers={"origin": "http://testserver"}
        ) as ws:
            ws.send_json({"type": "user_message", "text": "same origin"})
            assert ws.receive_json()["text"] == "ok"


def test_ws_rejects_untrusted_host_before_accept(tmp_path: Path) -> None:
    llm = ScriptedLLM([])

    with _client(tmp_path, llm) as client:
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect(
                "/ws",
                headers={
                    "host": "evil.example",
                    "origin": "http://evil.example",
                },
            ):
                pass
        assert rejected.value.code == 1008

    assert llm.calls == []


class _HangingWebSocket:
    def __init__(self) -> None:
        self.closed: int | None = None

    async def accept(self) -> None:
        return None

    async def send_json(self, payload: dict[str, Any]) -> None:
        await asyncio.Event().wait()

    async def close(self, code: int = 1000) -> None:
        self.closed = code


class _RecordingWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def accept(self) -> None:
        return None

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


@pytest.mark.anyio
async def test_broadcast_times_out_hanging_client() -> None:
    manager = ConnectionManager(send_timeout_sec=0.05)
    slow = _HangingWebSocket()
    fast = _RecordingWebSocket()
    await manager.connect(cast(Any, slow))
    await manager.connect(cast(Any, fast))

    await asyncio.wait_for(manager.broadcast({"type": "ping"}), timeout=1.0)

    assert fast.sent == [{"type": "ping"}]
    assert fast in manager._connections
    assert slow not in manager._connections
    assert slow.closed == 1008


def test_binary_ws_frame_is_rejected_and_connection_continues(
    tmp_path: Path,
) -> None:
    llm = ScriptedLLM([_final("ok")])

    with _client(tmp_path, llm) as client, client.websocket_connect("/ws") as ws:
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json() == {
            "type": "error",
            "code": "unsupported_frame",
            "message": "binary WebSocket frames are not supported",
        }

        ws.send_json({"type": "user_message", "text": "still alive"})
        assert ws.receive_json()["text"] == "ok"


class _BlockingLLM:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.anyio
async def test_mark_processed_error_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    bus = EventBus(settings.db_path)
    started = await bus.start()
    assert isinstance(started, Ok)
    llm = ScriptedLLM([_final("done")])
    sent: list[dict[str, Any]] = []
    reported = asyncio.Event()

    async def sender(payload: dict[str, Any]) -> None:
        sent.append(payload)
        if payload.get("code") == "db_error":
            reported.set()

    async def failing_mark_processed(event_id: str) -> Result[None, AppError]:
        return Err(AppError("db_error", "could not mark event processed"))

    monkeypatch.setattr(bus, "mark_processed", failing_mark_processed)
    assert isinstance(init_vault(settings.obsidian_vault_path), Ok)
    sandbox = LocalDevSandbox(SandboxMounts(workspace=settings.workspace_path))
    session = ForegroundSession(settings, bus, llm, sandbox, sender)
    await session.start()
    published = await bus.publish(UserMessageEvent(text="hi"))
    assert isinstance(published, Ok)

    try:
        await asyncio.wait_for(reported.wait(), timeout=1.0)
        await session.stop()
    finally:
        await bus.close()

    assert sent[0]["type"] == "assistant_message"
    assert sent[1] == {
        "type": "error",
        "code": "db_error",
        "message": "could not mark event processed",
    }


@pytest.mark.anyio
async def test_cancelled_event_is_marked_interrupted(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    bus = EventBus(settings.db_path)
    started = await bus.start()
    assert isinstance(started, Ok)
    llm = _BlockingLLM()
    sent: list[dict[str, Any]] = []

    async def sender(payload: dict[str, Any]) -> None:
        sent.append(payload)

    assert isinstance(init_vault(settings.obsidian_vault_path), Ok)
    sandbox = LocalDevSandbox(SandboxMounts(workspace=settings.workspace_path))
    session = ForegroundSession(settings, bus, llm, sandbox, sender)
    await session.start()
    event = UserMessageEvent(text="cancel me")
    published = await bus.publish(event)
    assert isinstance(published, Ok)

    try:
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        await session.stop()
    finally:
        await bus.close()

    connection = sqlite3.connect(settings.db_path)
    try:
        row = connection.execute(
            "SELECT status FROM events WHERE event_id = ?", (event.event_id,)
        ).fetchone()
    finally:
        connection.close()

    assert row is not None
    assert row[0] == "interrupted"
    assert sent == []


@pytest.mark.anyio
async def test_mark_interrupted_error_is_logged_and_cancel_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(tmp_path)
    bus = EventBus(settings.db_path)
    started = await bus.start()
    assert isinstance(started, Ok)
    llm = _BlockingLLM()

    async def failing_mark_interrupted(event_id: str) -> Result[None, AppError]:
        return Err(AppError("db_error", "could not mark event interrupted"))

    monkeypatch.setattr(bus, "mark_interrupted", failing_mark_interrupted)
    assert isinstance(init_vault(settings.obsidian_vault_path), Ok)
    sandbox = LocalDevSandbox(SandboxMounts(workspace=settings.workspace_path))
    session = ForegroundSession(settings, bus, llm, sandbox, _ignore)
    await session.start()
    event = UserMessageEvent(text="cancel me")
    published = await bus.publish(event)
    assert isinstance(published, Ok)

    try:
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        with caplog.at_level(logging.WARNING, logger="my_agents.sessions.foreground"):
            await session.stop()
    finally:
        await bus.close()

    assert any(
        event.event_id in record.getMessage() and "interrupted" in record.getMessage()
        for record in caplog.records
    )
