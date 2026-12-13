"""Foreground session: thin chat turn, tool calls, event handling and consumer loop."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.bus import (
    ApprovalResponseEvent,
    EventBus,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.config import Settings
from my_agents.harness import HistoryStore, ToolRegistry, bash_tool_spec
from my_agents.llm import LLMResponse, ToolCall
from my_agents.memory import Vault
from my_agents.sandbox import ApprovalGate, BashResult
from my_agents.sessions import BackgroundWorkerManager, ForegroundSession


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


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("LLM called more often than scripted")
        return self._responses.pop(0)


class RaisingLLM:
    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        raise RuntimeError("llm down")


class FakeSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.commands.append(command)
        return BashResult(stdout="bash-ok", stderr="", exit_code=0, timed_out=False, duration_ms=1)


class FinalLLM:
    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        return LLMResponse(content="final", tool_calls=())


class FakeGate:
    def __init__(self) -> None:
        self.resolved: list[tuple[str, bool]] = []

    def resolve(self, request_id: str, approved: bool) -> bool:
        self.resolved.append((request_id, approved))
        return True


def _session(tmp_path: Path, bus: EventBus, llm, *, sandbox=None, registry=None, gate=None, worker_manager=None):
    settings = _settings(tmp_path)
    return ForegroundSession(
        settings,
        bus,
        llm,
        sandbox or FakeSandbox(),
        Vault(tmp_path / "vault"),
        HistoryStore(tmp_path / "history.json"),
        tool_registry=registry,
        worker_manager=worker_manager,
        approval_gate=gate,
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
    session = _session(tmp_path, bus, ScriptedLLM([LLMResponse(content="hello", tool_calls=())]))

    assert not (tmp_path / "vault" / "MEMORY.md").exists()
    assert await session.run_turn("hi") == "hello"

    saved = session.history.load()
    assert saved[-1] == {"role": "assistant", "content": "hello"}
    assert any(m.get("content") == "hi" for m in saved)


def _seed_prompt_notes(vault: Vault) -> None:
    vault.ensure_initialized()
    for name in ("SOUL", "IDENTITY", "USER", "AGENTS", "MEMORY", "TOOLS", "PROACTIVE_PREFERENCES"):
        (vault.root / f"{name}.md").write_text(f"sentinel-{name}", encoding="utf-8")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "event",
    [
        HeartbeatEvent(summary="changed"),
        ScheduledTaskEvent(job_id="daily", prompt="daily brief"),
        McpNotificationEvent(source="calendar", event_name="changed", summary="new event"),
        WorkerCompletedEvent(task_id="lookup", kind="research", status="completed", summary="found"),
    ],
)
async def test_prompt_notes_follow_current_event_and_reload_between_turns(tmp_path: Path, bus: EventBus, event) -> None:
    llm = ScriptedLLM([LLMResponse("ok", ())] * 3)
    session = _session(tmp_path, bus, llm)
    _seed_prompt_notes(session.vault)

    await session.run_turn("agent_event")
    (session.vault.root / "SOUL.md").write_text("updated-persona", encoding="utf-8")
    await session.handle_event(event)
    await session.handle_event(UserMessageEvent(text="hello"))

    direct, proactive, next_turn = (call[0]["content"] for call in llm.calls)
    for prompt in (direct, proactive, next_turn):
        for name in ("IDENTITY", "USER", "AGENTS", "MEMORY"):
            assert f"sentinel-{name}" in prompt
        assert "sentinel-TOOLS" not in prompt
    assert "sentinel-SOUL" in direct
    assert "updated-persona" in proactive and "updated-persona" in next_turn
    assert "sentinel-SOUL" not in next_turn
    assert "sentinel-PROACTIVE_PREFERENCES" in proactive
    assert "sentinel-PROACTIVE_PREFERENCES" not in direct + next_turn
    assert "sentinel-" not in json.dumps(session.history.load())


@pytest.mark.anyio
async def test_delegation_keeps_chat_available_and_worker_context_scoped(tmp_path: Path, bus: EventBus) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class WorkerLLM(ScriptedLLM):
        async def chat(self, messages, tools=None, response_format=None, model=None):
            entered.set()
            await release.wait()
            return await super().chat(messages, tools)

    vault = Vault(tmp_path / "vault")
    _seed_prompt_notes(vault)
    worker = WorkerLLM([LLMResponse("found", ())])
    manager = BackgroundWorkerManager(bus, _settings(tmp_path), worker, FakeSandbox(), vault=vault)
    dispatch = ToolCall("lookup", "dispatch_worker", {"kind": "general", "prompt": "check notes"})
    llm = ScriptedLLM([LLMResponse("", (dispatch,)), LLMResponse("checking", ()), LLMResponse("still here", ())])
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
    for name in ("SOUL", "IDENTITY", "USER", "MEMORY", "PROACTIVE_PREFERENCES"):
        assert f"sentinel-{name}" not in system
    assert "private question" not in json.dumps(worker.calls)
    assert worker.calls[0][1] == {"role": "user", "content": "check notes"}


@pytest.mark.anyio
async def test_turn_runs_bash_custom_and_worker_tools(tmp_path: Path, bus: EventBus) -> None:
    sandbox = FakeSandbox()
    registry = ToolRegistry()

    async def execute_bash(args):
        result = await sandbox.execute(args["command"], args["timeout_sec"])
        return json.dumps({"stdout": result.stdout})

    registry.register(**bash_tool_spec()["function"], handler=execute_bash)
    custom_calls = []

    def custom(args):
        custom_calls.append(args)
        return {"echo": args["value"]}

    registry.register("custom", "custom tool", {"type": "object"}, custom)

    worker_manager = BackgroundWorkerManager(bus, _settings(tmp_path), FinalLLM(), FakeSandbox(), cua_runner=None)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall("1", "execute_bash", {"command": "echo hi", "timeout_sec": 5}),
                    ToolCall("2", "custom", {"value": 7}),
                    ToolCall("3", "dispatch_worker", {"kind": "general", "prompt": "background work"}),
                ),
            ),
            LLMResponse(content="all done", tool_calls=()),
        ]
    )
    session = _session(tmp_path, bus, llm, sandbox=sandbox, registry=registry, worker_manager=worker_manager)

    assert await session.run_turn("use tools") == "all done"
    assert sandbox.commands == ["echo hi"]
    assert custom_calls == [{"value": 7}]

    tool_messages = [m for m in llm.calls[-1] if m.get("role") == "tool"]
    assert len(tool_messages) == 3
    assert tool_messages[0]["content"] == '{"stdout": "bash-ok"}'
    assert json.loads(tool_messages[1]["content"]) == {"echo": 7}
    dispatched = json.loads(tool_messages[2]["content"])
    assert dispatched["status"] == "queued"
    assert dispatched["job_id"]


@pytest.mark.anyio
async def test_handle_event_dispatches_by_type(tmp_path: Path, bus: EventBus) -> None:
    llm = ScriptedLLM(
        [
            LLMResponse(content="user reply", tool_calls=()),
            LLMResponse(content="worker reply", tool_calls=()),
            LLMResponse(content="mcp reply", tool_calls=()),
        ]
    )
    gate = FakeGate()
    session = _session(tmp_path, bus, llm, gate=gate)

    assert await session.handle_event(UserMessageEvent(text="hello")) == "user reply"
    assert await session.handle_event(ApprovalResponseEvent(request_id="r-1", approved=True)) is None
    assert gate.resolved == [("r-1", True)]
    assert len(llm.calls) == 1

    worker_event = WorkerCompletedEvent(task_id="t-1", kind="bash", status="completed", summary="ok")
    assert await session.handle_event(worker_event) == "worker reply"
    assert worker_event.model_dump_json(exclude={"event_id", "created_at"}) in llm.calls[-1][-1]["content"]

    mcp_event = McpNotificationEvent(source="fs", event_name="changed", summary="note updated")
    assert await session.handle_event(mcp_event) == "mcp reply"
    assert "note updated" in llm.calls[-1][-1]["content"]


@pytest.mark.anyio
async def test_consumer_marks_processed_on_success(tmp_path: Path, bus: EventBus) -> None:
    llm = ScriptedLLM([LLMResponse(content="consumed", tool_calls=())])
    session = _session(tmp_path, bus, llm)

    await session.start()
    try:
        event = UserMessageEvent(text="from queue")
        await bus.publish(event)
        await _wait_status(tmp_path / "bus.db", event.event_id, "processed")
    finally:
        await session.stop()

    assert session.history.load()[-1] == {"role": "assistant", "content": "consumed"}


@pytest.mark.anyio
async def test_consumer_marks_failed_on_error(tmp_path: Path, bus: EventBus) -> None:
    session = _session(tmp_path, bus, RaisingLLM())

    await session.start()
    try:
        event = UserMessageEvent(text="explode")
        await bus.publish(event)
        await _wait_status(tmp_path / "bus.db", event.event_id, "failed")
    finally:
        await session.stop()


def _approval_batch() -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=(
            ToolCall("ask", "request_approval", {"action": "Run command", "detail": "echo ok"}),
            ToolCall("bash", "execute_bash", {"command": "echo ok", "timeout_sec": 5}),
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_approval_and_turn_listeners_are_scoped(tmp_path: Path, bus: EventBus, approved: bool) -> None:
    requested = asyncio.Event()

    async def notify(event):
        requested.set()

    gate = ApprovalGate(bus, on_request=notify)
    llm = ScriptedLLM([_approval_batch(), LLMResponse("first", ()), LLMResponse("second", ())])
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
    assert second == [{"role": "assistant", "content": "second"}]
    assert llm.calls[-1][1:] == history[:-1]


@pytest.mark.anyio
async def test_cancel_approval_releases_gate_and_turn(tmp_path: Path, bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    sandbox = FakeSandbox()
    llm = ScriptedLLM([_approval_batch(), LLMResponse("ok", ())])
    session = _session(tmp_path, bus, llm, sandbox=sandbox, gate=gate)
    started = asyncio.Event()
    async with asyncio.timeout(3):
        task = asyncio.create_task(session.run_turn("ask", on_message=lambda _: started.set()))
        await started.wait()
        assert gate.pending_requests()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.pending_requests() == []
        assert not sandbox.commands
        assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_failed_listener_leaves_valid_history(tmp_path: Path, bus: EventBus) -> None:
    def disconnect(message):
        raise ConnectionError("closed")

    session = _session(tmp_path, bus, ScriptedLLM([_approval_batch(), LLMResponse("ok", ())]))
    with pytest.raises(ConnectionError, match="closed"):
        await session.run_turn("ask", on_message=disconnect)
    assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_malformed_approval_blocks_earlier_action_and_retry(tmp_path: Path, bus: EventBus) -> None:
    _, bash = _approval_batch().tool_calls
    invalid = ToolCall("ask", "request_approval", {"action": ""})
    llm = ScriptedLLM([LLMResponse("", (bash, invalid)), LLMResponse("", (bash,)), LLMResponse("ok", ())])
    sandbox = FakeSandbox()
    session = _session(tmp_path, bus, llm, sandbox=sandbox, gate=ApprovalGate(bus))
    with pytest.raises(PermissionError):
        await session.run_turn("ask")
    assert not sandbox.commands
    assert await session.run_turn("next") == "ok"


@pytest.mark.anyio
async def test_multimodal_input_and_transient_deltas(tmp_path: Path, bus: EventBus) -> None:
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    received = []
    snapshots = []

    class StreamingLLM:
        async def chat(self, messages, tools=None, *, on_delta):
            assert messages[-1] == {"role": "user", "content": content}
            on_delta("this ")
            on_delta("image")
            assert len(session.history.load()) == 1
            return LLMResponse("this image", ())

    session = _session(tmp_path, bus, StreamingLLM())
    session.on_change = lambda: snapshots.append((session.turn_lock.locked(), len(session.history.load())))
    await session.run_turn(content, on_delta=received.append, on_message=received.append)
    assert received == ["this ", "image", {"role": "assistant", "content": "this image"}]
    assert snapshots == [(True, 1), (True, 2), (False, 2)]
    assert session.history.load()[0]["content"] == content


@pytest.mark.anyio
async def test_cancel_stream_keeps_partial_text_out_of_history(tmp_path: Path, bus: EventBus) -> None:
    started = asyncio.Event()

    class BlockingLLM:
        async def chat(self, messages, tools=None, *, on_delta):
            on_delta("partial")
            started.set()
            await asyncio.Event().wait()

    session = _session(tmp_path, bus, BlockingLLM())
    deltas: list[str] = []
    task = asyncio.create_task(session.run_turn("question", on_delta=deltas.append))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert deltas == ["partial"]
    assert session.history.load() == [{"role": "user", "content": "question"}]
    assert not session.turn_lock.locked()


@pytest.mark.anyio
async def test_heartbeat_history_contains_only_changes(tmp_path: Path, bus: EventBus) -> None:
    session = _session(tmp_path, bus, FinalLLM())
    await session.handle_event(HeartbeatEvent(modified=["USER.md"]))
    assert json.loads(session.history.load()[0]["content"]) == {"event_type": "heartbeat", "modified": ["USER.md"]}
