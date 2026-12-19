"""Local interval timing: identifiable delays, correlation and redaction."""

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from models import ScriptedModel, call, reply
from opentelemetry import trace
from pydantic_ai import FunctionToolset
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models import CompletedStreamedResponse
from pydantic_ai.usage import RequestUsage

from my_agents import timing
from my_agents.agents.conversation import ForegroundSession, HistoryStore
from my_agents.agents.harness import AgentHarness
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import Settings
from my_agents.events import EventBus, WorkerCompletedEvent
from my_agents.events.consumer import EventConsumer
from my_agents.execution import BashResult
from my_agents.interfaces.ag_ui import AgUIService

_ALLOWED_KEYS = {
    "event",
    "source",
    "clock",
    "span",
    "at_ms",
    "duration_ms",
    "status",
    "request_id",
    "worker_id",
    "parent_id",
    "event_id",
    "actor",
    "tool",
    "tool_span_id",
    "seq",
    "resumed",
    "event_type",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "time_to_first_chunk_ms",
}


class FakeSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        return BashResult(stdout="SECRET_TOOL_OUTPUT", stderr="", exit_code=0, timed_out=False, duration_ms=1)


class TimedScriptedModel(ScriptedModel):
    def __init__(self, steps):
        super().__init__()
        self.steps = list(steps)
        self.entered = asyncio.Event()
        self.started = 0
        self.respond.side_effect = self._respond

    async def _respond(self, snapshot, **kwargs):
        self.started += 1
        if self.started == 1:
            self.entered.set()
        delay, response = self.steps.pop(0)
        await asyncio.sleep(delay)
        return response


@pytest.fixture
def timing_logs() -> Iterator[list[str]]:
    records: list[str] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = Handler()
    old_level = timing._LOG.level
    timing._LOG.addHandler(handler)
    timing._LOG.setLevel(logging.INFO)
    try:
        yield records
    finally:
        timing._LOG.removeHandler(handler)
        timing._LOG.setLevel(old_level)


def _logs(records: list[str]) -> list[dict]:
    return [json.loads(line) for line in records]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "app.db",
    )


def _assert_redacted(records: list[str]) -> None:
    text = "\n".join(records)
    for sentinel in (
        "SECRET_USER",
        "SECRET_REPLY",
        "SECRET_TOOL_OUTPUT",
        "SECRET_QUERY",
        "SECRET_URL",
        "SECRET_PAGE",
        "SECRET_PROVIDER_ERROR",
        "SECRET_WORKER_PROMPT",
        "SECRET_WORKER_OUTPUT",
        "SECRET_TOOL_DEFINITION",
        "secret-token",
    ):
        assert sentinel not in text
    for entry in _logs(records):
        assert set(entry) <= _ALLOWED_KEYS
        assert entry["source"] == "server"
        assert entry["clock"] == "monotonic"


@pytest.mark.anyio
async def test_foreground_intervals_are_identifiable(tmp_path: Path, timing_logs: list[str]) -> None:
    toolset = FunctionToolset()

    @toolset.tool_plain
    async def lookup(query: str):
        """SECRET_TOOL_DEFINITION"""
        await asyncio.sleep(0.06)
        return "SECRET_TOOL_OUTPUT"

    llm = TimedScriptedModel(
        [
            (0.05, reply("", (call("t1", "lookup", {"query": "SECRET_QUERY"}),))),
            (0.04, reply("SECRET_REPLY", ())),
            (0.03, reply("second", ())),
        ]
    )
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    first_id = "1" * 32
    second_id = "2" * 32
    first = asyncio.create_task(session.run_turn("SECRET_USER", turn_id=first_id))
    await llm.entered.wait()
    second = asyncio.create_task(session.run_turn("SECRET_USER", turn_id=second_id))
    assert await first == "SECRET_REPLY"
    assert await second == "second"

    entries = _logs(timing_logs)
    turns = {entry["request_id"]: entry for entry in entries if entry["span"] == "turn"}
    assert turns[first_id]["duration_ms"] >= 100
    assert turns[first_id]["status"] == "ok"
    assert turns[second_id]["status"] == "ok"

    waits = {entry["request_id"]: entry for entry in entries if entry["span"] == "turn_lock_wait"}
    assert waits[first_id]["duration_ms"] < 50
    assert waits[second_id]["duration_ms"] >= 50

    models = [entry for entry in entries if entry["span"] == "model_request"]
    assert [(entry["request_id"], entry["seq"]) for entry in models] == [
        (first_id, 1),
        (first_id, 2),
        (second_id, 1),
    ]
    assert all(entry["duration_ms"] >= 20 for entry in models)
    assert models[0]["duration_ms"] >= 40
    assert models[1]["duration_ms"] >= 30

    tools = [entry for entry in entries if entry["span"] == "tool"]
    assert len(tools) == 1
    assert tools[0]["tool"] == "lookup"
    assert tools[0]["request_id"] == first_id
    assert tools[0]["seq"] == 1
    assert tools[0]["duration_ms"] >= 50
    assert tools[0]["status"] == "ok"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_web_tool_failures_have_status_without_content(tmp_path: Path, timing_logs: list[str], mocker) -> None:
    post_calls = 0

    async def slow_post(*args, **kwargs):
        nonlocal post_calls
        post_calls += 1
        await asyncio.sleep(0.03)
        if post_calls == 1:
            return httpx.Response(
                200,
                request=httpx.Request("POST", "http://127.0.0.1:8888/search"),
                json={
                    "results": [
                        {
                            "url": "https://example.org/SECRET_URL",
                            "title": "SECRET_TITLE",
                            "content": "SECRET_SNIPPET",
                        }
                    ]
                },
            )
        raise httpx.ConnectError("SECRET_PROVIDER_ERROR")

    async def slow_download(url: str, **kwargs):
        await asyncio.sleep(0.04)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<main>SECRET_PAGE</main>",
        )

    mocker.patch.object(httpx.AsyncClient, "post", side_effect=slow_post)
    mocker.patch("my_agents.agents.harness.web.safe_download", side_effect=slow_download)
    settings = _settings(tmp_path).model_copy(update={"searxng_port": 8888})
    llm = TimedScriptedModel(
        [
            (0.01, reply("", (call("s1", "search", {"query": "SECRET_QUERY", "timeout_sec": 5}),))),
            (0.01, reply("", (call("r1", "read_page", {"url": "https://example.org/SECRET_URL", "timeout_sec": 5}),))),
            (0.01, reply("", (call("s2", "search", {"query": "SECRET_QUERY", "timeout_sec": 5}),))),
            (0.01, reply("done", ())),
        ]
    )
    session = ForegroundSession(
        AgentHarness(settings, FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
    )
    assert await session.run_turn("SECRET_USER", turn_id="3" * 32) == "done"

    tools = [entry for entry in _logs(timing_logs) if entry["span"] == "tool"]
    assert [(entry["tool"], entry["status"]) for entry in tools] == [
        ("search", "ok"),
        ("read_page", "ok"),
        ("search", "error"),
    ]
    assert all(entry["duration_ms"] >= 20 for entry in tools)
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_worker_and_completion_turn_share_anonymous_ids(tmp_path: Path, timing_logs: list[str]) -> None:
    settings = _settings(tmp_path)
    harness = AgentHarness(settings, FakeSandbox())
    bus = EventBus(tmp_path / "app.db")
    store = SQLiteJobStore(tmp_path / "app.db")
    await bus.start()
    worker_model = TimedScriptedModel([(0.05, reply("SECRET_WORKER_OUTPUT", ()))])
    manager = BackgroundWorkerManager(bus.publish, harness, worker_model, jobs=store)
    parent_model = TimedScriptedModel(
        [
            (0.01, reply("", (call("d1", "dispatch_worker", {"prompt": "SECRET_WORKER_PROMPT"}),))),
            (0.02, reply("SEARCHING", ())),
            (0.03, reply("FOLLOWUP", ())),
        ]
    )
    session = ForegroundSession(
        harness,
        parent_model,
        HistoryStore(tmp_path / "context.json"),
        worker_manager=manager,
        bus=bus,
    )
    seen: list[WorkerCompletedEvent] = []

    async def handler(event):
        if isinstance(event, WorkerCompletedEvent):
            seen.append(event)
        return await session.handle_event(event)

    consumer = EventConsumer(bus, handler)
    await manager.start()
    await consumer.start()
    try:
        assert await session.run_turn("SECRET_USER", turn_id="4" * 32) == "SEARCHING"
        async with asyncio.timeout(3):
            while (
                not seen or session.snapshot().busy or not any('"span":"event_handle"' in line for line in timing_logs)
            ):
                await asyncio.sleep(0.01)
        assert len(parent_model.steps) == 0
        event = seen[0]
    finally:
        await consumer.stop()
        await manager.stop()
        await store.close()
        await bus.close()

    entries = _logs(timing_logs)
    origin = "4" * 32
    worker_entries = [entry for entry in entries if entry["span"] == "worker"]
    assert len(worker_entries) == 1
    worker = worker_entries[0]
    assert worker["request_id"] == origin
    assert worker["parent_id"] == origin
    assert worker["worker_id"]
    assert worker["resumed"] is False
    assert worker["duration_ms"] >= 40
    assert worker["status"] == "ok"

    dispatch = [entry for entry in entries if entry["span"] == "tool" and entry["tool"] == "dispatch_worker"]
    assert len(dispatch) == 1
    assert dispatch[0]["request_id"] == origin

    worker_models = [entry for entry in entries if entry.get("actor") == "worker" and entry["span"] == "model_request"]
    assert [(entry["request_id"], entry["worker_id"]) for entry in worker_models] == [(origin, worker["worker_id"])]

    finish = next(entry for entry in entries if entry["span"] == "worker_finish")
    assert finish["request_id"] == origin
    assert finish["parent_id"] == origin
    assert finish["worker_id"] == worker["worker_id"]
    assert finish["event_id"] == event.event_id
    assert finish["status"] == "ok"

    event_handles = [entry for entry in entries if entry["span"] == "event_handle"]
    assert len(event_handles) == 1
    assert event_handles[0]["request_id"] == event.event_id
    assert event_handles[0]["worker_id"] == worker["worker_id"]

    turns = [entry for entry in entries if entry["span"] == "turn"]
    followup = next(entry for entry in turns if entry["request_id"] == event.event_id)
    assert followup["worker_id"] == worker["worker_id"]
    assert followup["event_type"] == "worker_completed"
    assert followup["duration_ms"] >= 20
    assert followup["status"] == "ok"
    followup_models = [
        entry for entry in entries if entry.get("actor") == "foreground" and entry["request_id"] == event.event_id
    ]
    assert [entry["span"] for entry in followup_models] == ["turn_lock_wait", "model_request", "turn"]
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_worker_resume_is_marked(tmp_path: Path, timing_logs: list[str]) -> None:
    settings = _settings(tmp_path)
    harness = AgentHarness(settings, FakeSandbox())
    store = SQLiteJobStore(tmp_path / "app.db")
    bus = EventBus(tmp_path / "app.db")
    await bus.start()
    manager = BackgroundWorkerManager(bus.publish, harness, TimedScriptedModel([(0.02, reply("ok", ()))]), jobs=store)
    job = await store.create_job("5" * 32, {"prompt": "SECRET_WORKER_PROMPT", "timeout_sec": None}, status="running")
    try:
        await manager._run(job)
    finally:
        await store.close()
        await bus.close()
    worker = next(entry for entry in _logs(timing_logs) if entry["span"] == "worker")
    assert worker["resumed"] is True
    assert worker["status"] == "ok"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_timing_failure_does_not_break_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing_logs: list[str]
) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("SECRET_PROVIDER_ERROR")

    monkeypatch.setattr(timing._LOG, "info", fail)
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        TimedScriptedModel([(0.01, reply("SECRET_REPLY", ()))]),
        HistoryStore(tmp_path / "context.json"),
    )
    assert await session.run_turn("SECRET_USER", turn_id="6" * 32) == "SECRET_REPLY"
    assert timing_logs == []


@pytest.mark.anyio
async def test_model_failure_marks_error_without_exception_text(tmp_path: Path, timing_logs: list[str]) -> None:
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        ScriptedModel([RuntimeError("SECRET_PROVIDER_ERROR")]),
        HistoryStore(tmp_path / "context.json"),
    )
    with pytest.raises(RuntimeError):
        await session.run_turn("SECRET_USER", turn_id="7" * 32)
    entries = _logs(timing_logs)
    model = next(entry for entry in entries if entry["span"] == "model_request")
    turn = next(entry for entry in entries if entry["span"] == "turn")
    assert model["status"] == "error"
    assert turn["status"] == "error"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_delivery_span_correlates_with_turn(tmp_path: Path, timing_logs: list[str]) -> None:
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        TimedScriptedModel([(0.03, reply("SECRET_REPLY", ()))]),
        HistoryStore(tmp_path / "context.json"),
    )
    service = AgUIService(session)
    chunks = [chunk async for chunk in service._stream("run-1", "SECRET_USER")]
    assert chunks
    entries = _logs(timing_logs)
    turn = next(entry for entry in entries if entry["span"] == "turn")
    delivery = next(entry for entry in entries if entry["span"] == "delivery")
    model = next(entry for entry in entries if entry["span"] == "model_request")
    assert turn["at_ms"] <= model["at_ms"] < delivery["at_ms"]
    assert delivery["request_id"] == turn["request_id"]
    assert delivery["event_type"] == "ag_ui"
    assert delivery["status"] == "ok"
    assert delivery["duration_ms"] >= 0
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_streaming_first_chunk_time_is_recorded_not_first_text(tmp_path: Path, timing_logs: list[str]) -> None:
    llm = TimedScriptedModel(
        [
            (0.05, reply("", (call("t1", "lookup", {"query": "SECRET_QUERY"}),))),
            (0.03, reply("SECRET_REPLY", ())),
        ]
    )
    toolset = FunctionToolset()

    @toolset.tool_plain
    async def lookup(query: str):
        return "SECRET_TOOL_OUTPUT"

    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    assert await session.run_turn("SECRET_USER", turn_id="8" * 32) == "SECRET_REPLY"
    models = [entry for entry in _logs(timing_logs) if entry["span"] == "model_request"]
    assert len(models) == 2
    assert models[0]["time_to_first_chunk_ms"] >= 40
    assert models[0]["time_to_first_chunk_ms"] <= models[0]["duration_ms"] + 5
    assert models[1]["time_to_first_chunk_ms"] >= 20
    assert all("input_tokens" in entry and "output_tokens" in entry for entry in models)
    assert all("cache_read_tokens" not in entry for entry in models)
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_tokens_are_recorded_and_non_streaming_has_no_first_chunk_time(
    tmp_path: Path, timing_logs: list[str]
) -> None:
    settings = _settings(tmp_path)
    harness = AgentHarness(settings, FakeSandbox())
    store = SQLiteJobStore(tmp_path / "app.db")
    bus = EventBus(tmp_path / "app.db")
    await bus.start()
    response = ModelResponse(
        parts=[TextPart("SECRET_WORKER_OUTPUT")],
        usage=RequestUsage(input_tokens=123, output_tokens=45, cache_read_tokens=100),
    )
    manager = BackgroundWorkerManager(bus.publish, harness, ScriptedModel([response]), jobs=store)
    job = await store.create_job("9" * 32, {"prompt": "SECRET_WORKER_PROMPT", "timeout_sec": None}, status="running")
    try:
        await manager._run(job)
    finally:
        await store.close()
        await bus.close()
    model = next(entry for entry in _logs(timing_logs) if entry["span"] == "model_request")
    assert model["status"] == "ok"
    assert model["input_tokens"] == 123
    assert model["output_tokens"] == 45
    assert model["cache_read_tokens"] == 100
    assert "time_to_first_chunk_ms" not in model
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_cache_read_tokens_are_recorded_for_streaming_foreground(tmp_path: Path, timing_logs: list[str]) -> None:
    response = ModelResponse(
        parts=[TextPart("SECRET_REPLY")],
        usage=RequestUsage(input_tokens=12000, output_tokens=45, cache_read_tokens=11776),
    )

    class UsageStreamingModel(ScriptedModel):
        @asynccontextmanager
        async def request_stream(self, messages, model_settings, model_request_parameters, run_context=None):
            await asyncio.sleep(0.01)
            yield CompletedStreamedResponse(
                response, model_request_parameters=model_request_parameters, replay_events=True
            )

    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        UsageStreamingModel(),
        HistoryStore(tmp_path / "context.json"),
    )
    assert await session.run_turn("SECRET_USER", turn_id="c" * 32) == "SECRET_REPLY"
    model = next(entry for entry in _logs(timing_logs) if entry["span"] == "model_request")
    assert model["input_tokens"] == 12000
    assert model["output_tokens"] == 45
    assert model["cache_read_tokens"] == 11776
    assert model["time_to_first_chunk_ms"] >= 0
    _assert_redacted(timing_logs)


def test_cache_read_tokens_distinguish_missing_zero_and_fallback(timing_logs: list[str]) -> None:
    tracer = timing._TRACER_PROVIDER.get_tracer("timing-test")
    base = {
        "gen_ai.operation.name": "chat",
        "gen_ai.response.model": "test-model",
        "gen_ai.usage.input_tokens": 10,
    }
    cases = (
        base,
        {**base, "gen_ai.usage.cache_read.input_tokens": 0},
        {**base, "gen_ai.usage.details.cache_read_tokens": 4},
        {**base, "gen_ai.usage.cache_read.input_tokens": 6, "gen_ai.usage.details.cache_read_tokens": 4},
        {**base, "gen_ai.usage.cache_read.input_tokens": -1},
    )
    for attrs in cases:
        with tracer.start_as_current_span("chat test-model", attributes=attrs):
            pass
    models = [entry for entry in _logs(timing_logs) if entry["span"] == "model_request"]
    assert [entry.get("cache_read_tokens") for entry in models] == [None, 0, 4, 6, None]
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_cancelled_model_request_is_marked_without_tokens(tmp_path: Path, timing_logs: list[str]) -> None:
    llm = TimedScriptedModel([(1.0, reply("SECRET_REPLY", ()))])
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
    )
    task = asyncio.create_task(session.run_turn("SECRET_USER", turn_id="a" * 32))
    await llm.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    entries = _logs(timing_logs)
    model = next(entry for entry in entries if entry["span"] == "model_request")
    turn = next(entry for entry in entries if entry["span"] == "turn")
    assert model["status"] == "cancelled"
    assert turn["status"] == "cancelled"
    assert "input_tokens" not in model
    assert "output_tokens" not in model
    assert "cache_read_tokens" not in model
    assert "time_to_first_chunk_ms" not in model
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_failed_turn_records_delivery_error(tmp_path: Path, timing_logs: list[str]) -> None:
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        ScriptedModel([RuntimeError("SECRET_PROVIDER_ERROR")]),
        HistoryStore(tmp_path / "context.json"),
    )
    chunks = [chunk async for chunk in AgUIService(session)._stream("run-1", "SECRET_USER")]
    assert any('"type":"RUN_ERROR"' in chunk for chunk in chunks)
    deliveries = [entry for entry in _logs(timing_logs) if entry["span"] == "delivery"]
    assert len(deliveries) == 1
    assert deliveries[0]["status"] == "error"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_bash_timeout_marks_tool_error(tmp_path: Path, timing_logs: list[str]) -> None:
    class TimeoutSandbox(FakeSandbox):
        async def execute(self, command: str, timeout_sec: int) -> BashResult:
            return BashResult(stdout="", stderr="", exit_code=124, timed_out=True, duration_ms=1)

    bash = call("c1", "execute_bash", {"command": "sleep 10", "timeout_sec": 1})
    llm = TimedScriptedModel([(0, reply("", (bash,))), (0, reply("timed out", ()))])
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), TimeoutSandbox()), llm, HistoryStore(tmp_path / "context.json")
    )
    assert await session.run_turn("SECRET_USER", turn_id="b" * 32) == "timed out"
    tool = next(entry for entry in _logs(timing_logs) if entry["span"] == "tool")
    assert tool["tool"] == "execute_bash"
    assert tool["status"] == "error"
    _assert_redacted(timing_logs)


def test_otel_instrumentation_is_local_and_content_free() -> None:
    settings = timing.INSTRUMENTATION
    assert settings.include_content is False
    assert settings.include_binary_content is False
    assert settings.include_model_request_parameters is False
    assert settings.include_message_history is False
    assert timing._TRACER_PROVIDER is not trace.get_tracer_provider()


@pytest.mark.anyio
async def test_parallel_sandbox_phases_identify_their_tool(tmp_path: Path, timing_logs: list[str]) -> None:
    class Sandbox(FakeSandbox):
        async def execute(self, command: str, timeout_sec: int) -> BashResult:
            with timing.measure("sandbox_prepare", tool="execute_bash"):
                await asyncio.sleep(0)
                return await super().execute(command, timeout_sec)

    async def run(n: int):
        bash = call(f"call{n}", "execute_bash", {"command": "true", "timeout_sec": 5})
        model = TimedScriptedModel([(0, reply("", (bash,))), (0, reply("ok", ()))])
        session = ForegroundSession(
            AgentHarness(_settings(tmp_path), Sandbox()), model, HistoryStore(tmp_path / f"{n}.json")
        )
        await session.run_turn("SECRET_USER", turn_id=str(n) * 32)

    await asyncio.gather(run(1), run(2))
    entries = _logs(timing_logs)
    ids = {e["tool_span_id"] for e in entries if e["span"] == "tool"}
    assert len(ids) == 2
    assert {e["tool_span_id"] for e in entries if e["span"] == "sandbox_prepare"} == ids
    _assert_redacted(timing_logs)
