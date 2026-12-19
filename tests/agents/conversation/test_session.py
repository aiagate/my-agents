"""Foreground session: thin chat turn, tool calls, event handling and consumer loop."""

import asyncio
import json
import sqlite3
import sys
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path

import httpx2
import pytest
from mcp_server import write_mcp_server
from models import ScriptedModel, reply
from models import call as tool_call
from openai import AsyncOpenAI
from pydantic_ai import FunctionToolset, ModelResponse
from pydantic_ai.models.function import DeltaThinkingPart, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from my_agents.agents.conversation import ForegroundSession, HistoryStore
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.prompt import HEARTBEAT_SILENT
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import Settings
from my_agents.events import (
    EventBus,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.events.consumer import EventConsumer
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalGate
from my_agents.memory import Vault


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
    )


def _without_timestamp(entry: dict) -> dict:
    return {key: value for key, value in entry.items() if key != "timestamp"}


def _without_timestamps(entries: list[dict]) -> list[dict]:
    return [_without_timestamp(entry) for entry in entries]


class FakeSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.commands.append(command)
        return BashResult(stdout="bash-ok", stderr="", exit_code=0, timed_out=False, duration_ms=1)


def _session(
    tmp_path: Path,
    bus: EventBus,
    llm,
    *,
    sandbox=None,
    registry=None,
    gate=None,
    worker_manager=None,
    settings=None,
    vault=None,
    on_turn_log=None,
):
    settings = settings or _settings(tmp_path)
    return ForegroundSession(
        AgentHarness(settings, sandbox or FakeSandbox(), Vault(tmp_path / "vault")),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(registry,) if registry else (),
        worker_manager=worker_manager,
        approval_gate=gate,
        bus=bus,
        vault=vault,
        on_turn_log=on_turn_log,
    )


async def _event_status(db_path: Path, event_id: str) -> str | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status FROM events WHERE event_id=?", (event_id,)).fetchone()
    return None if row is None else row[0]


async def _wait_status(db_path: Path, event_id: str, expected: str) -> None:
    for _ in range(400):
        if await _event_status(db_path, event_id) == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"event {event_id} never became {expected}")


@pytest.mark.anyio
async def test_turn_succeeds_without_memory_index(tmp_path: Path, bus: EventBus) -> None:
    session = _session(tmp_path, bus, ScriptedModel([reply(content="hello", tool_calls=())]))

    assert not (tmp_path / "vault" / "MEMORY.md").exists()
    assert await session.run_turn("hi") == "hello"

    saved = session.history.load()
    assert _without_timestamp(saved[-1]) == {"role": "assistant", "content": "hello"}
    assert any(m.get("content") == "hi" for m in saved)


@pytest.mark.anyio
async def test_mcp_tools_reach_foreground(tmp_path: Path, bus: EventBus) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps({"mcpServers": {"srv": {"command": sys.executable, "args": [str(script)]}}}),
        encoding="utf-8",
    )
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
        mcp_config_path=config,
    )
    llm = ScriptedModel([reply(content="hello", tool_calls=())])
    session = _session(tmp_path, bus, llm, settings=settings)

    assert await session.run_turn("hi") == "hello"
    call_args = llm.respond.await_args
    assert call_args is not None
    names = {tool.name for tool in call_args.kwargs["tools"]}
    assert {"srv_echo", "srv_ping", "srv_hidden"} <= names


def _seed_prompt_notes(vault: Vault) -> None:
    vault.ensure_initialized()
    profile = vault.root / "agents" / "default"
    profile.mkdir(parents=True, exist_ok=True)
    for name in ("USER", "MEMORY"):
        (vault.root / f"{name}.md").write_text(f"sentinel-{name}", encoding="utf-8")
    for name in ("SOUL", "IDENTITY", "AGENTS", "TOOLS", "PROACTIVE_PREFERENCES"):
        (profile / f"{name}.md").write_text(f"sentinel-{name}", encoding="utf-8")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "event",
    [
        HeartbeatEvent(),
        ScheduledTaskEvent(job_id="daily", prompt="daily brief"),
        McpNotificationEvent(source="calendar", event_name="changed", summary="new event"),
        WorkerCompletedEvent(task_id="lookup", status="completed", summary="found"),
    ],
)
async def test_prompt_notes_follow_current_event_and_reload_between_turns(tmp_path: Path, bus: EventBus, event) -> None:
    llm = ScriptedModel([reply("ok", ())] * 3)
    session = _session(tmp_path, bus, llm)
    vault = Vault(tmp_path / "vault")
    _seed_prompt_notes(vault)

    await session.run_turn("agent_event")
    (vault.root / "agents" / "default" / "SOUL.md").write_text("updated-persona", encoding="utf-8")
    await session.handle_event(event)
    await session.handle_event(UserMessageEvent(text="hello"))

    direct, proactive, next_turn = (call[0]["content"] for call in llm.calls)
    for prompt in (direct, proactive, next_turn):
        for name in ("IDENTITY", "USER", "AGENTS", "MEMORY", "PROACTIVE_PREFERENCES"):
            assert f"sentinel-{name}" in prompt
        assert "sentinel-TOOLS" not in prompt
    assert "sentinel-SOUL" in direct
    assert "updated-persona" in proactive and "updated-persona" in next_turn
    assert "sentinel-SOUL" not in next_turn
    assert proactive == next_turn
    assert "sentinel-" not in json.dumps(session.history.load())


@pytest.mark.anyio
async def test_delegation_keeps_chat_available_and_worker_context_scoped(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class WorkerLLM(ScriptedModel):
        async def answer(self, messages, info):
            entered.set()
            await release.wait()
            return await super().answer(messages, info)

    vault = Vault(tmp_path / "vault")
    _seed_prompt_notes(vault)
    worker = WorkerLLM([reply("found", ())])
    manager = BackgroundWorkerManager(
        bus.publish, AgentHarness(_settings(tmp_path), FakeSandbox(), vault), worker, jobs=store
    )
    dispatch = tool_call("lookup", "dispatch_worker", {"prompt": "check notes"})
    llm = ScriptedModel([reply("", (dispatch,)), reply("checking", ()), reply("still here", ())])
    session = _session(tmp_path, bus, llm, worker_manager=manager)
    try:
        async with asyncio.timeout(3):
            assert await session.run_turn("private question") == "checking"
            await entered.wait()
            assert await session.run_turn("hello?") == "still here"
            release.set()
            event = await bus.next_event()
            assert isinstance(event, WorkerCompletedEvent) and event.summary == "found"
    finally:
        await manager.stop()

    system = worker.calls[0][0]["content"]
    assert "sentinel-AGENTS" in system and "sentinel-TOOLS" in system
    assert "sentinel-USER" in system and "sentinel-MEMORY" in system
    for name in ("SOUL", "IDENTITY", "PROACTIVE_PREFERENCES"):
        assert f"sentinel-{name}" not in system
    assert "private question" not in json.dumps(worker.calls)
    assert worker.calls[0][1] == {"role": "user", "content": "check notes"}


@pytest.mark.anyio
async def test_turn_runs_bash_custom_and_worker_tools(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    sandbox = FakeSandbox()
    registry = FunctionToolset()
    custom_calls = []

    @registry.tool_plain
    def custom(value: int):
        custom_calls.append({"value": value})
        return {"echo": value}

    worker_manager = BackgroundWorkerManager(
        bus.publish, AgentHarness(_settings(tmp_path), FakeSandbox()), ScriptedModel([reply("final")]), jobs=store
    )
    llm = ScriptedModel(
        [
            reply(
                content="",
                tool_calls=(
                    tool_call("1", "execute_bash", {"command": "echo hi", "timeout_sec": 5}),
                    tool_call("2", "custom", {"value": 7}),
                    tool_call("3", "dispatch_worker", {"prompt": "background work"}),
                ),
            ),
            reply(content="all done", tool_calls=()),
        ]
    )
    session = _session(tmp_path, bus, llm, sandbox=sandbox, registry=registry, worker_manager=worker_manager)

    assert await session.run_turn("use tools") == "all done"
    assert sandbox.commands == ["echo hi"]
    assert custom_calls == [{"value": 7}]

    tool_messages = [m for m in llm.calls[-1] if m.get("role") == "tool"]
    assert len(tool_messages) == 3
    assert json.loads(tool_messages[0]["content"])["stdout"] == "bash-ok"
    assert json.loads(tool_messages[1]["content"]) == {"echo": 7}
    dispatched = json.loads(tool_messages[2]["content"])
    assert dispatched["status"] == "queued"
    assert dispatched["job_id"]
    await worker_manager.stop()


@pytest.mark.anyio
async def test_handle_event_dispatches_by_type(tmp_path: Path, bus: EventBus) -> None:
    llm = ScriptedModel(
        [
            reply(content="user reply", tool_calls=()),
            reply(content="worker reply", tool_calls=()),
            reply(content="mcp reply", tool_calls=()),
        ]
    )
    session = _session(tmp_path, bus, llm)

    assert await session.handle_event(UserMessageEvent(text="hello")) == "user reply"
    assert len(llm.calls) == 1

    worker_event = WorkerCompletedEvent(task_id="t-1", status="completed", summary="ok")
    assert await session.handle_event(worker_event) == "worker reply"
    assert worker_event.model_dump_json(exclude={"event_id", "created_at"}) in llm.calls[-1][-1]["content"]

    mcp_event = McpNotificationEvent(source="fs", event_name="changed", summary="note updated")
    assert await session.handle_event(mcp_event) == "mcp reply"
    assert "note updated" in llm.calls[-1][-1]["content"]


@pytest.mark.anyio
async def test_consumer_marks_processed_on_success(tmp_path: Path, bus: EventBus) -> None:
    llm = ScriptedModel([reply(content="consumed", tool_calls=())])
    session = _session(tmp_path, bus, llm)

    consumer = EventConsumer(bus, session.handle_event)
    await consumer.start()
    try:
        event = UserMessageEvent(text="from queue")
        await bus.publish(event)
        await _wait_status(tmp_path / "bus.db", event.event_id, "processed")
    finally:
        await consumer.stop()

    assert _without_timestamp(session.history.load()[-1]) == {"role": "assistant", "content": "consumed"}


@pytest.mark.anyio
async def test_consumer_marks_failed_on_error(tmp_path: Path, bus: EventBus) -> None:
    session = _session(tmp_path, bus, ScriptedModel([RuntimeError("llm down")]))

    consumer = EventConsumer(bus, session.handle_event)
    errors = []
    consumer.on_error = lambda kind, exc: errors.append((kind, type(exc)))
    await consumer.start()
    try:
        event = UserMessageEvent(text="explode")
        await bus.publish(event)
        await _wait_status(tmp_path / "bus.db", event.event_id, "failed")
    finally:
        await consumer.stop()
    assert errors == [("event_failed", RuntimeError)]


def _approval_batch() -> ModelResponse:
    return reply(
        content="",
        tool_calls=(
            tool_call("ask", "request_approval", {"action": "Run command", "detail": "echo ok"}),
            tool_call("bash", "execute_bash", {"command": "echo ok", "timeout_sec": 5}),
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_approval_and_turn_listeners_are_scoped(tmp_path: Path, bus: EventBus, approved: bool) -> None:
    requested = asyncio.Event()

    async def notify(event):
        requested.set()

    gate = ApprovalGate(on_request=notify)
    llm = ScriptedModel([_approval_batch(), reply("first", ()), reply("second", ())])
    sandbox = FakeSandbox()
    session = _session(tmp_path, bus, llm, sandbox=sandbox, gate=gate)
    first, second = [], []
    async with asyncio.timeout(3):
        active = asyncio.create_task(session.run_turn("one", on_message=first.append))
        await requested.wait()
        queued = asyncio.create_task(session.run_turn("two", on_message=second.append))
        await asyncio.sleep(0)
        assert not queued.done()
        assert not sandbox.commands
        assert len(first) == 1
        [request] = gate.pending_requests()
        assert (request.action_summary, request.reason) == ("Run command", "echo ok")
        assert gate.resolve(request.request_id, approved)
        assert await active == "first"
        assert await queued == "second"
    assert sandbox.commands == (["echo ok"] if approved else [])
    history = session.history.load()
    assert first == history[1:5]
    assert json.loads(first[1]["content"]) == {"approved": approved}
    assert _without_timestamps(second) == [{"role": "assistant", "content": "second"}]
    model_entries = []
    for message in llm.calls[-1][1:]:
        entry = dict(message)
        if entry["role"] == "user":
            entry["content"] = entry["content"].split("\n", 1)[-1]
        model_entries.append(entry)
    assert model_entries == _without_timestamps(history[:-1])


@pytest.mark.anyio
async def test_cancel_approval_releases_gate_and_turn(tmp_path: Path, bus: EventBus) -> None:
    gate = ApprovalGate()
    sandbox = FakeSandbox()
    llm = ScriptedModel([_approval_batch(), reply("ok", ())])
    session = _session(tmp_path, bus, llm, sandbox=sandbox, gate=gate)
    started = asyncio.Event()
    async with asyncio.timeout(3):
        task = asyncio.create_task(session.run_turn("ask", turn_id="active", on_message=lambda _: started.set()))
        await started.wait()
        while not gate.pending_requests():
            await asyncio.sleep(0)
        snapshot = session.snapshot()
        assert snapshot.busy and snapshot.active_turn_id == "active"
        assert snapshot.approvals == tuple(gate.pending_requests())
        assert not await session.stop_turn("stale")
        assert await session.stop_turn("active")
        assert not session.snapshot().busy
        assert session.snapshot().approvals == ()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.pending_requests() == []
        assert not sandbox.commands
        assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_failed_listener_leaves_valid_history(tmp_path: Path, bus: EventBus) -> None:
    def disconnect(message):
        raise ConnectionError("closed")

    session = _session(tmp_path, bus, ScriptedModel([_approval_batch(), reply("ok", ())]))
    with pytest.raises(ConnectionError, match="closed"):
        await session.run_turn("ask", on_message=disconnect)
    assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_malformed_approval_blocks_earlier_action_and_retry(tmp_path: Path, bus: EventBus) -> None:
    _, bash = _approval_batch().tool_calls
    invalid = tool_call("ask", "request_approval", {"action": ""})
    llm = ScriptedModel([reply("", (bash, invalid)), reply("", (bash,)), reply("ok", ())])
    sandbox = FakeSandbox()
    session = _session(tmp_path, bus, llm, sandbox=sandbox, gate=ApprovalGate())
    with pytest.raises(PermissionError):
        await session.run_turn("ask")
    assert not sandbox.commands
    assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_multimodal_input_and_transient_deltas(tmp_path: Path, bus: EventBus) -> None:
    content = [
        {
            "type": "image",
            "source": {"type": "file", "value": "a.png", "mimeType": "image/png"},
            "metadata": {"filename": "a.png", "path": "/workspace/attachments/a.png", "size": 12},
        }
    ]
    received = []
    snapshots = []

    async def stream(messages, info):
        assert "/workspace/attachments/a.png" in str(messages[-1].parts[0].content)
        yield "this "
        yield "image"
        assert len(session.history.load()) == 1

    session = _session(tmp_path, bus, FunctionModel(stream_function=stream))
    session.on_change = lambda: snapshots.append((session.snapshot().busy, len(session.history.load())))
    await session.run_turn(content, on_delta=received.append, on_message=received.append)
    assert received[:2] == ["this ", "image"]
    assert _without_timestamp(received[2]) == {"role": "assistant", "content": "this image"}
    assert snapshots == [(True, 1), (True, 2), (False, 2)]
    assert session.history.load()[0]["content"] == content


@pytest.mark.anyio
async def test_cancel_stream_keeps_partial_text_out_of_history(tmp_path: Path, bus: EventBus) -> None:
    started = asyncio.Event()

    async def stream(messages, info):
        yield "partial"
        started.set()
        await asyncio.Event().wait()

    session = _session(tmp_path, bus, FunctionModel(stream_function=stream))
    deltas: list[str] = []
    task = asyncio.create_task(session.run_turn("question", on_delta=deltas.append))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert deltas == ["partial"]
    assert _without_timestamps(session.history.load()) == [{"role": "user", "content": "question"}]
    assert not session.snapshot().busy


@pytest.mark.anyio
@pytest.mark.parametrize("silent", [HEARTBEAT_SILENT, "   "])
async def test_heartbeat_silent_check_leaves_history_chat_and_push_untouched(
    tmp_path: Path, bus: EventBus, silent: str
) -> None:
    llm = ScriptedModel([reply(silent)])
    session = _session(tmp_path, bus, llm)
    previous = [
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": "previous answer"},
    ]
    session.history.save(previous)
    finished, changes = [], []
    session.on_finish = lambda *args: finished.append(args)
    session.on_change = lambda: changes.append(True)

    assert await session.handle_event(HeartbeatEvent()) == ""

    assert len(llm.calls) == 1
    assert "periodic heartbeat" not in llm.calls[0][0]["content"]
    assert HEARTBEAT_SILENT not in llm.calls[0][0]["content"]
    assert "periodic heartbeat" in llm.calls[0][-1]["content"]
    assert HEARTBEAT_SILENT in llm.calls[0][-1]["content"]
    assert session.history.load() == previous
    assert finished == [] and changes == []


@pytest.mark.anyio
async def test_heartbeat_quiet_check_hides_its_internal_busy_state(tmp_path: Path, bus: EventBus) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowModel(ScriptedModel):
        async def answer(self, messages, info):
            entered.set()
            await release.wait()
            return await super().answer(messages, info)

    session = _session(tmp_path, bus, SlowModel([reply(HEARTBEAT_SILENT)]))
    changes = []
    session.on_change = lambda: changes.append(True)
    task = asyncio.create_task(session.handle_event(HeartbeatEvent()))
    await asyncio.wait_for(entered.wait(), 1)

    assert session.snapshot().busy is False
    assert session.snapshot().active_turn_id is None
    assert changes == []

    release.set()
    assert await task == ""
    assert session.snapshot().busy is False
    assert changes == []


@pytest.mark.anyio
async def test_user_message_cancels_hidden_heartbeat(tmp_path: Path, bus: EventBus) -> None:
    entered = asyncio.Event()
    calls = 0

    class SlowModel(ScriptedModel):
        async def answer(self, messages, info):
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await asyncio.Event().wait()
            return await super().answer(messages, info)

    session = _session(tmp_path, bus, SlowModel([reply("user reply")]))
    finished = []
    session.on_finish = lambda *args: finished.append(args)
    heartbeat = asyncio.create_task(session.handle_event(HeartbeatEvent()))
    await asyncio.wait_for(entered.wait(), 1)
    assert session.snapshot().busy is False

    async with asyncio.timeout(2):
        assert await session.run_turn("hello") == "user reply"
    assert await heartbeat == ""
    assert _without_timestamps(session.history.load()) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "user reply"},
    ]
    assert len(finished) == 1
    assert finished[0][0] is None and finished[0][2] == "user reply"


@pytest.mark.anyio
async def test_heartbeat_failure_keeps_the_error_notification_path(tmp_path: Path, bus: EventBus) -> None:
    session = _session(tmp_path, bus, ScriptedModel([RuntimeError("llm down")]))
    finished = []
    session.on_finish = lambda *args: finished.append(args)
    event = HeartbeatEvent()

    with pytest.raises(RuntimeError, match="llm down"):
        await session.handle_event(event)

    assert finished == [(event, event.event_id, None)]
    assert session.snapshot().busy is False


@pytest.mark.anyio
async def test_heartbeat_action_reveals_busy_state_and_clears_it(tmp_path: Path, bus: EventBus) -> None:
    command = tool_call("check", "execute_bash", {"command": "date", "timeout_sec": 5})
    entered, release = asyncio.Event(), asyncio.Event()

    class PauseAfterTool(ScriptedModel):
        async def answer(self, messages, info):
            if len(self.calls) == 1:
                entered.set()
                await release.wait()
            return await super().answer(messages, info)

    llm = PauseAfterTool([reply("", (command,)), reply("done")])
    session = _session(tmp_path, bus, llm, sandbox=FakeSandbox())
    event = HeartbeatEvent()
    task = asyncio.create_task(session.handle_event(event))
    await asyncio.wait_for(entered.wait(), 1)

    snapshot = session.snapshot()
    assert snapshot.busy is True
    assert snapshot.active_turn_id == event.event_id
    assert session.history.load()[0]["name"] == "agent_event"

    release.set()
    assert await task == "done"
    assert session.snapshot().busy is False
    assert _without_timestamp(session.history.load()[-1]) == {"role": "assistant", "content": "done"}


@pytest.mark.anyio
async def test_heartbeat_publishes_approvals_after_it_starts_acting(tmp_path: Path, bus: EventBus) -> None:
    ask = tool_call("ask", "request_approval", {"action": "send report"})
    session = _session(
        tmp_path,
        bus,
        ScriptedModel([reply("", (ask,)), reply("prepared")]),
        gate=ApprovalGate(),
    )
    event = HeartbeatEvent()
    task = asyncio.create_task(session.handle_event(event))
    async with asyncio.timeout(2):
        while not session.snapshot().approvals:
            await asyncio.sleep(0.01)

    snapshot = session.snapshot()
    assert snapshot.busy is True
    assert snapshot.active_turn_id == event.event_id
    assert [request.action_summary for request in snapshot.approvals] == ["send report"]

    assert session.resolve_approval(snapshot.approvals[0].request_id, True)
    assert await task == "prepared"
    assert session.snapshot().busy is False


@pytest.mark.anyio
async def test_heartbeat_acts_with_tools_and_reports_only_when_useful(tmp_path: Path, bus: EventBus) -> None:
    command = tool_call("check", "execute_bash", {"command": "date", "timeout_sec": 5})
    llm = ScriptedModel([reply("", (command,)), reply("The time zone changed.")])
    sandbox = FakeSandbox()
    session = _session(tmp_path, bus, llm, sandbox=sandbox)
    finished = []
    session.on_finish = lambda *args: finished.append(args)
    event = HeartbeatEvent()

    assert await session.handle_event(event) == "The time zone changed."

    assert sandbox.commands == ["date"]
    assert json.dumps({"event_type": "heartbeat"}) in llm.calls[0][-1]["content"]
    assert "periodic heartbeat" not in llm.calls[0][0]["content"]
    assert HEARTBEAT_SILENT not in llm.calls[0][0]["content"]
    assert "periodic heartbeat" in llm.calls[0][-1]["content"]
    assert HEARTBEAT_SILENT in llm.calls[0][-1]["content"]
    history = session.history.load()
    assert history[0]["name"] == "agent_event"
    assert json.loads(history[0]["content"]) == {"event_type": "heartbeat"}
    assert history[1]["role"] == "assistant" and history[1]["tool_calls"][0]["id"] == "check"
    assert history[2]["role"] == "tool" and history[2]["tool_call_id"] == "check"
    assert _without_timestamp(history[-1]) == {"role": "assistant", "content": "The time zone changed."}
    assert finished == [(event, event.event_id, "The time zone changed.")]


@pytest.mark.anyio
async def test_heartbeat_can_end_quietly_after_tool_research(tmp_path: Path, bus: EventBus) -> None:
    command = tool_call("check", "execute_bash", {"command": "date", "timeout_sec": 5})
    llm = ScriptedModel([reply("", (command,)), reply(HEARTBEAT_SILENT)])
    sandbox = FakeSandbox()
    session = _session(tmp_path, bus, llm, sandbox=sandbox)
    finished = []
    session.on_finish = lambda *args: finished.append(args)
    event = HeartbeatEvent()

    assert await session.handle_event(event) == ""

    assert sandbox.commands == ["date"]
    assert finished == [(event, event.event_id, "")]
    history = session.history.load()
    assert history[-1]["role"] == "tool"
    assert all(HEARTBEAT_SILENT not in str(entry.get("content", "")) for entry in history)


@pytest.mark.anyio
async def test_heartbeat_does_not_interrupt_an_active_user_turn(tmp_path: Path, bus: EventBus) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowModel(ScriptedModel):
        async def answer(self, messages, info):
            entered.set()
            await release.wait()
            return await super().answer(messages, info)

    llm = SlowModel([reply("user reply")])
    session = _session(tmp_path, bus, llm)
    task = asyncio.create_task(session.run_turn("hello"))
    await asyncio.wait_for(entered.wait(), 1)
    try:
        assert await session.handle_event(HeartbeatEvent()) == ""
    finally:
        release.set()
        assert await task == "user reply"
    assert len(llm.calls) == 1
    assert session.history.load()[0]["content"] == "hello"


@pytest.mark.anyio
async def test_tool_can_prune_history_before_next_model_request(tmp_path: Path, bus: EventBus) -> None:
    tools = FunctionToolset()

    @tools.tool_plain
    def prune() -> str:
        session.history.save(session.history.load()[2:])
        return "pruned"

    model = ScriptedModel([reply("old answer"), reply("", [tool_call("p", "prune", {})]), reply("done")])
    session = _session(tmp_path, bus, model, registry=tools)
    await session.run_turn("old question")
    assert await session.run_turn("remove outdated messages") == "done"
    assert "old question" not in json.dumps(model.calls[-1])
    assert model.calls[-1][-1]["content"] == "pruned"
    assert "## Runtime" in model.calls[-1][0]["content"]


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [True, 0, -1, "2", 1.2, None])
async def test_invalid_bash_timeout_never_executes(tmp_path: Path, bus: EventBus, bad) -> None:
    sandbox = FakeSandbox()
    command = tool_call("cmd", "execute_bash", {"command": "echo bad", "timeout_sec": bad})
    model = ScriptedModel([reply("", [command]), reply("invalid")])
    session = _session(tmp_path, bus, model, sandbox=sandbox)
    assert await session.run_turn("bad arguments") == "invalid"
    assert not sandbox.commands
    assert "timeout_sec" in model.calls[-1][-1]["content"]


@pytest.mark.anyio
async def test_reasoning_round_trips_without_becoming_a_chat_reply(tmp_path: Path, bus: EventBus) -> None:
    async def stream(messages, info):
        yield {0: DeltaThinkingPart(content="thinking")}
        yield "answer"

    session = _session(tmp_path, bus, FunctionModel(stream_function=stream))
    received = []
    await session.run_turn("first", on_message=received.append)
    assert _without_timestamps(received) == [{"role": "assistant", "content": "answer"}]
    history = session.history.load()
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert json.loads(session.history.backup_path.read_text()) == history
    await session.run_turn("second")
    assert [m["role"] for _, m in session.visible_messages()] == ["user", "assistant"] * 2


@pytest.mark.anyio
@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
async def test_reasoning_field_stays_within_turn_across_pruning_and_drops_next_turn(
    tmp_path: Path, bus: EventBus, field: str
) -> None:
    tools = FunctionToolset()
    requests = []

    @tools.tool_plain
    def prune() -> str:
        session.history.save(session.history.load()[2:])
        return "pruned"

    def provider(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content)["messages"])
        if len(requests) == 1:
            call = {"index": 0, "id": "p", "type": "function", "function": {"name": "prune", "arguments": "{}"}}
            deltas = [{"role": "assistant", field: "thinking"}, {"content": "intro"}, {"tool_calls": [call]}]
            finish = "tool_calls"
        else:
            deltas = [{"role": "assistant", "content": "done"}]
            finish = "stop"
        stream = ""
        for delta in [*deltas, {}]:
            choice = {"index": 0, "delta": delta, "finish_reason": None if delta else finish}
            chunk = {
                "id": "test",
                "created": 1,
                "object": "chat.completion.chunk",
                "model": "mock",
                "choices": [choice],
            }
            stream += f"data: {json.dumps(chunk)}\n\n"
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream + "data: [DONE]\n\n")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
        client = AsyncOpenAI(base_url="https://mock.invalid/v1", api_key="dummy", http_client=http, max_retries=0)
        model = OpenAIChatModel("mock", provider=OpenAIProvider(openai_client=client))
        session = _session(tmp_path, bus, model, registry=tools)
        session.history.save(
            [{"role": "user", "content": "old question"}, {"role": "assistant", "content": "old answer"}]
        )
        await session.run_turn("first")
        await session.run_turn("second")

    assert len(requests) == 3
    assert any(m.get("content") == "old question" for m in requests[0])
    # Same turn after pruning: keep the reasoning field for the in-progress tool call.
    assert all(m.get("content") != "old question" for m in requests[1])
    same_turn = next(m for m in requests[1] if m["role"] == "assistant")
    assert same_turn["content"] == "intro"
    assert same_turn[field] == "thinking"
    assert same_turn["tool_calls"][0]["id"] == "p"
    result = next(m for m in requests[1] if m["role"] == "tool")
    assert result["tool_call_id"] == "p" and result["content"] == "pruned"
    # Next turn: completed past turns must not resend reasoning fields.
    assert all("reasoning" not in m and "reasoning_content" not in m for m in requests[2])
    assert all(m["role"] != "reasoning" for m in session.history.load())


@pytest.mark.anyio
async def test_foreground_prefix_and_tools_stay_identical_across_turn_types(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    from my_agents.scheduling import AgentScheduler

    vault = Vault(tmp_path / "vault")
    _seed_prompt_notes(vault)
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
        searxng_port=8888,
    )
    scheduler = AgentScheduler(bus.publish)
    scheduler.start()
    harness = AgentHarness(settings, FakeSandbox(), vault)
    workers = BackgroundWorkerManager(bus.publish, harness, ScriptedModel([reply("bg")]), jobs=store)
    gate = ApprovalGate()
    llm = ScriptedModel(
        [
            reply("u1"),
            reply(HEARTBEAT_SILENT),
            reply("", (tool_call("sched", "schedule_task", {"task": {"job_id": "x", "prompt": "p", "hour": 8}}),)),
            reply("sched-done"),
            reply("worker-ok"),
            reply("worker-fail"),
            reply("mcp-ok"),
            reply("u2"),
        ]
    )
    session = ForegroundSession(
        harness,
        llm,
        HistoryStore(tmp_path / "context.json"),
        worker_manager=workers,
        approval_gate=gate,
        scheduler=scheduler,
    )
    try:
        await session.handle_event(UserMessageEvent(text="first"))
        await session.handle_event(HeartbeatEvent())
        await session.handle_event(ScheduledTaskEvent(job_id="daily", prompt="brief"))
        await session.handle_event(WorkerCompletedEvent(task_id="w1", status="completed", summary="done"))
        await session.handle_event(WorkerCompletedEvent(task_id="w2", status="failed", summary="TimeoutError: boom"))
        await session.handle_event(McpNotificationEvent(source="gh", event_name="push", summary="commit"))
        await session.handle_event(UserMessageEvent(text="second"))
    finally:
        scheduler.stop()
        await workers.stop()

    systems = [call.args[0][0]["content"] for call in llm.respond.await_args_list]
    assert len(set(systems)) == 1
    assert "Scheduler time:" not in systems[0]
    assert "sentinel-PROACTIVE_PREFERENCES" in systems[0]
    tool_schemas = [
        [(t.name, t.parameters_json_schema) for t in call.kwargs["tools"]] for call in llm.respond.await_args_list
    ]
    assert all(schema == tool_schemas[0] for schema in tool_schemas[1:])
    assert [job.id for job in scheduler.list_jobs(builtin=False)] == ["x"]
    assert json.loads(llm.calls[3][-1]["content"])["created"] is True
    assert all("Scheduler time:" in llm.calls[i][-1]["content"] for i in (0, 1, 2, 4, 5, 6, 7))


@pytest.mark.anyio
async def test_worker_failure_notice_precedes_followup_and_stays_in_context(tmp_path: Path, bus: EventBus) -> None:
    model = ScriptedModel([reply("次の手順", ()), reply("了解", ())])
    session = _session(tmp_path, bus, model)
    event = WorkerCompletedEvent(task_id="worker-1", status="failed", summary="ModelTimeoutError: private response")
    await session.handle_event(event)
    await session.run_turn("続きは？")
    notice, followup, question, answer = [m for _, m in session.visible_messages()]
    assert "サブエージェント" in notice["content"] and "モデルの応答" in notice["content"]
    assert "private response" not in notice["content"]
    assert "ModelTimeoutError: private response" in model.calls[0][-1]["content"]
    assert notice["content"] in str(model.calls[1])
    assert "private response" not in str(model.calls[1])
    assert [m["content"] for m in (followup, question, answer)] == ["次の手順", "続きは？", "了解"]


@pytest.mark.anyio
async def test_turn_completion_appends_raw_conversation(tmp_path: Path, bus: EventBus) -> None:
    command = tool_call("t1", "execute_bash", {"command": "echo secret", "timeout_sec": 5})
    llm = ScriptedModel([reply("", (command,)), reply("done", ())])
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, llm, vault=vault)

    assert await session.run_turn("hello raw log", turn_id="turn-raw") == "done"

    log_path = vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md"
    text = log_path.read_text(encoding="utf-8")
    assert "<!-- turn:turn-raw at:" in text
    assert "## User" in text and "## Assistant" in text
    assert "hello raw log" in text
    assert "[tool_call] execute_bash(" in text
    assert "done" in text
    assert "bash-ok" not in text


@pytest.mark.anyio
async def test_crash_recovery_final_reply_appends_l0_once(tmp_path: Path, bus: EventBus) -> None:
    vault = Vault(tmp_path / "vault")
    model = ScriptedModel([])
    history = HistoryStore(tmp_path / "context.json")
    history.save(
        [
            {"role": "user", "content": "send report"},
            {"role": "assistant", "content": "delivered"},
        ]
    )
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox(), Vault(tmp_path / "vault")),
        model,
        history,
        bus=bus,
        vault=vault,
    )
    event = UserMessageEvent(text="send report")
    bus.checkpoint(event.event_id).save(offset=0, started=True)

    assert await session.run_turn("send report", event=event) == "delivered"
    assert not model.calls
    log_path = vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md"
    text = log_path.read_text(encoding="utf-8")
    assert f"<!-- turn:{event.event_id} at:" in text
    assert "send report" in text and "delivered" in text

    bus.checkpoint(event.event_id).save(offset=0, started=True)
    assert await session.run_turn("send report", event=event) == "delivered"
    assert log_path.read_text(encoding="utf-8") == text


@pytest.mark.anyio
async def test_cancelled_turn_appends_committed_entries_to_l0(tmp_path: Path, bus: EventBus) -> None:
    gate = ApprovalGate()
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, ScriptedModel([_approval_batch()]), gate=gate, vault=vault)
    recorded = asyncio.Event()
    task = asyncio.create_task(
        session.run_turn("cancel me", turn_id="cancel-turn", on_message=lambda _: recorded.set())
    )
    async with asyncio.timeout(3):
        await recorded.wait()
        while not gate.pending_requests():
            await asyncio.sleep(0)
        assert await session.stop_turn("cancel-turn")
        with pytest.raises(asyncio.CancelledError):
            await task

    log_path = vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md"
    text = log_path.read_text(encoding="utf-8")
    assert "<!-- turn:cancel-turn at:" in text
    assert "cancel me" in text
    assert "[tool_call] request_approval(" in text


@pytest.mark.anyio
async def test_l0_log_keeps_turn_when_history_pruned_during_turn(tmp_path: Path, bus: EventBus) -> None:
    tools = FunctionToolset()

    @tools.tool_plain
    def prune() -> str:
        session.history.save(session.history.load()[1:])
        return "pruned"

    model = ScriptedModel([reply("", [tool_call("p", "prune", {})]), reply("finished")])
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, model, registry=tools, vault=vault)

    assert await session.run_turn("keep me in l0") == "finished"
    assert "keep me in l0" not in json.dumps(session.history.load())

    text = (vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md").read_text(encoding="utf-8")
    assert "keep me in l0" in text
    assert "finished" in text


@pytest.mark.anyio
async def test_silent_heartbeat_does_not_append_l0_log(tmp_path: Path, bus: EventBus) -> None:
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, ScriptedModel([reply(HEARTBEAT_SILENT)]), vault=vault)

    assert await session.handle_event(HeartbeatEvent()) == ""

    assert not (vault.root / "raw").exists()


@pytest.mark.anyio
async def test_l0_log_failure_does_not_break_turn(tmp_path: Path, bus: EventBus) -> None:
    def fail(entries):
        raise OSError("disk full")

    session = _session(tmp_path, bus, ScriptedModel([reply("hello", ())]), on_turn_log=fail)

    assert await session.run_turn("hi") == "hello"


@pytest.mark.anyio
async def test_turn_log_is_appended_before_mark_processed(
    tmp_path: Path, bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, ScriptedModel([reply("done")]), vault=vault)
    original = bus.mark_processed
    observed: list[bool] = []

    async def mark_processed(event_id: str) -> None:
        log_path = vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md"
        observed.append(log_path.exists() and f"<!-- turn:{event_id} at:" in log_path.read_text(encoding="utf-8"))
        await original(event_id)

    monkeypatch.setattr(bus, "mark_processed", mark_processed)

    assert await session.run_turn("hi", turn_id="ordered") == "done"
    assert observed == [True]


@pytest.mark.anyio
async def test_failed_turn_does_not_append_completed_l0_entry(tmp_path: Path, bus: EventBus) -> None:
    vault = Vault(tmp_path / "vault")
    session = _session(tmp_path, bus, ScriptedModel([RuntimeError("boom")]), vault=vault)

    with pytest.raises(RuntimeError, match="boom"):
        await session.run_turn("fail me", turn_id="failed-turn")

    assert not (vault.root / "raw").exists()


@pytest.mark.anyio
async def test_shutdown_cancel_skips_l0_and_restart_resume_records_full_turn(tmp_path: Path) -> None:
    db_path = tmp_path / "bus.db"
    vault = Vault(tmp_path / "vault")
    history = HistoryStore(tmp_path / "context.json")
    entered = asyncio.Event()

    class BlockingModel(ScriptedModel):
        async def answer(self, messages, info):
            entered.set()
            await asyncio.Event().wait()

    bus = EventBus(db_path)
    await bus.start()
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox(), Vault(tmp_path / "vault")),
        BlockingModel([]),
        history,
        bus=bus,
        vault=vault,
    )
    async with asyncio.timeout(3):
        task = asyncio.create_task(session.run_turn("write report", turn_id="resume-turn"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await bus.close()
    assert not (vault.root / "raw").exists()

    resumed = ScriptedModel([reply("final answer")])
    bus2 = EventBus(db_path)
    await bus2.start()
    session2 = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox(), Vault(tmp_path / "vault")),
        resumed,
        history,
        bus=bus2,
        vault=vault,
    )
    try:
        event = await asyncio.wait_for(bus2.next_event(), 1)
        assert await session2.handle_event(event) == "final answer"
        await bus2.mark_processed(event.event_id)
    finally:
        await bus2.close()

    log_path = vault.root / "raw" / "conversations" / f"{datetime.now():%Y-%m-%d}.md"
    text = log_path.read_text(encoding="utf-8")
    assert text.count("<!-- turn:resume-turn at:") == 1
    assert "write report" in text
    assert "final answer" in text


@pytest.mark.anyio
async def test_context_json_stores_timestamps_without_leaking_into_visible_content(
    tmp_path: Path, bus: EventBus
) -> None:
    from my_agents.interfaces.ag_ui.live import messages as ag_ui_messages

    command = tool_call("t1", "execute_bash", {"command": "echo hi", "timeout_sec": 5})
    llm = ScriptedModel([reply("", (command,)), reply("done", ())])
    session = _session(tmp_path, bus, llm, sandbox=FakeSandbox())

    assert await session.run_turn("hello") == "done"

    history = session.history.load()
    assert [entry["role"] for entry in history] == ["user", "assistant", "tool", "assistant"]
    for entry in history:
        assert isinstance(entry["timestamp"], str)
        assert datetime.fromisoformat(entry["timestamp"]).tzinfo is not None
    user_content = next(entry["content"] for entry in history if entry["role"] == "user")
    assert user_content == "hello"
    assert [m["content"] for m in ag_ui_messages(session) if m["role"] == "user"] == ["hello"]
    assert all(not str(entry.get("content", "")).startswith("[") for _, entry in session.visible_messages())
    assert llm.calls[-1][1]["content"] == "hello"
