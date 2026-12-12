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
    McpNotificationEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.config import Settings
from my_agents.harness import HistoryStore, ToolRegistry, bash_tool_spec
from my_agents.llm import LLMResponse, ToolCall
from my_agents.memory import Vault
from my_agents.sandbox import BashResult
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

    worker_manager = BackgroundWorkerManager(
        bus, _settings(tmp_path), FinalLLM(), FakeSandbox(), cua_runner=None
    )
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall("1", "execute_bash", {"command": "echo hi", "timeout_sec": 5}),
                    ToolCall("2", "custom", {"value": 7}),
                    ToolCall("3", "dispatch_worker", {"kind": "bash", "prompt": "background work"}),
                ),
            ),
            LLMResponse(content="all done", tool_calls=()),
        ]
    )
    session = _session(
        tmp_path, bus, llm, sandbox=sandbox, registry=registry, worker_manager=worker_manager
    )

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
