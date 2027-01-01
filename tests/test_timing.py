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
    "model_span_id",
    "error_kind",
    "retry_kind",
    "retry_cause",
    "attempt",
    "max_retries",
    "outcome",
    "http_attempts",
    "retry_count",
    "first_error_kind",
    "retry_outcome",
    "recovered_attempt",
    "added_ms",
    "same_kind_repeats",
    "retry_inputs",
    "model_seq",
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
        "SECRET_ARG",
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
    assert not [entry for entry in entries if entry["span"] in {"retry", "model_attempt"}]
    assert all(
        not ({"retry_inputs", "http_attempts", "retry_count", "retry_outcome", "error_kind"} & set(entry))
        for entry in models
    )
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


def _sse_reply(text: str) -> str:
    chunks = [
        {
            "id": "test",
            "created": 123,
            "object": "chat.completion.chunk",
            "model": "test-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}],
        }
        for delta in [{"role": "assistant", "content": text}, {}]
    ]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


async def _no_sleep(*args, **kwargs):
    return None


def _chat_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_base_url="http://llm.local/v1",
        llm_model="test-model",
        llm_api_key="dummy",
        workspace_path=tmp_path / "ws",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "db",
    )


@pytest.mark.anyio
async def test_communication_retry_429_recovers_correlated_with_model_request(
    tmp_path: Path, timing_logs: list[str], mocker
) -> None:
    from functools import partial

    import httpx2

    from my_agents.agents.llm import chat_model

    attempts = 0

    def provider(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx2.Response(
                429,
                headers={"Retry-After": "0"},
                json={"error": {"message": "SECRET_PROVIDER_ERROR"}},
            )
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=_sse_reply("SECRET_REPLY"))

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(provider))
    mocker.patch("my_agents.agents.llm.AsyncOpenAI", partial(timing.TimedAsyncOpenAI, http_client=http))
    settings = _chat_settings(tmp_path)
    model = chat_model(settings)
    assert model is not None
    mocker.patch.object(model.client, "_sleep_for_retry", side_effect=_no_sleep)
    session = ForegroundSession(AgentHarness(settings, FakeSandbox()), model, HistoryStore(tmp_path / "context.json"))
    assert await session.run_turn("SECRET_USER", turn_id="b" * 32) == "SECRET_REPLY"
    await model.client.close()
    assert attempts == 2

    entries = _logs(timing_logs)
    model_entry = next(entry for entry in entries if entry["span"] == "model_request")
    assert model_entry["status"] == "ok"
    assert model_entry["http_attempts"] == 2
    assert model_entry["retry_count"] == 1
    assert model_entry["first_error_kind"] == "http_429"
    assert model_entry["retry_outcome"] == "recovered"
    assert model_entry["recovered_attempt"] == 2
    assert model_entry["same_kind_repeats"] == 0
    assert model_entry["added_ms"] >= 0
    attempt_entries = sorted(
        (entry for entry in entries if entry["span"] == "model_attempt"), key=lambda entry: entry["at_ms"]
    )
    assert [(entry["attempt"], entry["status"], entry.get("error_kind")) for entry in attempt_entries] == [
        (1, "error", "http_429"),
        (2, "ok", None),
    ]
    assert all(entry["model_span_id"] == model_entry["model_span_id"] for entry in attempt_entries)
    assert all(entry["request_id"] == model_entry["request_id"] == "b" * 32 for entry in attempt_entries)
    assert not [entry for entry in entries if entry["span"] == "retry"]
    assert "retry_inputs" not in model_entry
    assert "llm.local" not in "\n".join(timing_logs)
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_communication_retry_connection_exhaustion_is_classified(
    tmp_path: Path, timing_logs: list[str], mocker
) -> None:
    from functools import partial

    import httpx2
    from pydantic_ai.exceptions import ModelConnectionError

    from my_agents.agents.llm import chat_model

    def provider(request):
        raise httpx2.ConnectError("SECRET_PROVIDER_ERROR")

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(provider))
    mocker.patch("my_agents.agents.llm.AsyncOpenAI", partial(timing.TimedAsyncOpenAI, http_client=http))
    settings = _chat_settings(tmp_path)
    model = chat_model(settings)
    assert model is not None
    mocker.patch.object(model.client, "_sleep_for_retry", side_effect=_no_sleep)
    session = ForegroundSession(AgentHarness(settings, FakeSandbox()), model, HistoryStore(tmp_path / "context.json"))
    with pytest.raises(ModelConnectionError):
        await session.run_turn("SECRET_USER", turn_id="d" * 32)
    await model.client.close()

    entries = _logs(timing_logs)
    model_entry = next(entry for entry in entries if entry["span"] == "model_request")
    assert model_entry["status"] == "error"
    assert model_entry["error_kind"] == "connection"
    assert model_entry["http_attempts"] == 3
    assert model_entry["retry_count"] == 2
    assert model_entry["first_error_kind"] == "connection"
    assert model_entry["retry_outcome"] == "exhausted"
    assert model_entry["same_kind_repeats"] == 2
    assert "recovered_attempt" not in model_entry
    attempt_entries = sorted(
        (entry for entry in entries if entry["span"] == "model_attempt"), key=lambda entry: entry["at_ms"]
    )
    assert [(entry["attempt"], entry["status"], entry.get("error_kind")) for entry in attempt_entries] == [
        (1, "error", "connection"),
        (2, "error", "connection"),
        (3, "error", "connection"),
    ]
    assert all(entry["model_span_id"] == model_entry["model_span_id"] for entry in attempt_entries)
    turn = next(entry for entry in entries if entry["span"] == "turn")
    assert turn["status"] == "error"
    assert turn["error_kind"] == "connection"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_tool_validation_retry_recovers_without_marking_normal_next_call(
    tmp_path: Path, timing_logs: list[str]
) -> None:
    toolset = FunctionToolset()

    @toolset.tool_plain
    async def lookup(query: str):
        return "SECRET_TOOL_OUTPUT"

    llm = ScriptedModel(
        [
            reply("", (call("t1", "lookup", {}),)),
            reply("", (call("t2", "lookup", {"query": "SECRET_QUERY"}),)),
            reply("SECRET_REPLY", ()),
        ]
    )
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    assert await session.run_turn("SECRET_USER", turn_id="e" * 32) == "SECRET_REPLY"

    entries = _logs(timing_logs)
    models = [entry for entry in entries if entry["span"] == "model_request"]
    assert [entry["seq"] for entry in models] == [1, 2, 3]
    assert "retry_inputs" not in models[0]
    assert models[1]["retry_inputs"] == 1
    assert models[1]["retry_cause"] == "validation_error"
    assert "retry_inputs" not in models[2]
    retries = [entry for entry in entries if entry["span"] == "retry"]
    assert len(retries) == 1
    retry = retries[0]
    assert retry["retry_kind"] == "tool_validation"
    assert retry["retry_cause"] == "validation_error"
    assert retry["tool"] == "lookup"
    assert retry["attempt"] == 1
    assert retry["max_retries"] == 1
    assert retry["outcome"] == "recovered"
    assert retry["model_seq"] == 1
    assert retry["request_id"] == "e" * 32
    tools = [entry for entry in entries if entry["span"] == "tool"]
    assert [(entry["tool"], entry["status"]) for entry in tools] == [("lookup", "ok")]
    assert not [entry for entry in entries if entry["span"] == "model_attempt"]
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_tool_validation_retry_exhausts_and_records_repeat(tmp_path: Path, timing_logs: list[str]) -> None:
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    toolset = FunctionToolset()

    @toolset.tool_plain
    async def lookup(query: str):
        return "SECRET_TOOL_OUTPUT"

    llm = ScriptedModel(
        [
            reply("", (call("t1", "lookup", {}),)),
            reply("", (call("t2", "lookup", {}),)),
        ]
    )
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    with pytest.raises(UnexpectedModelBehavior):
        await session.run_turn("SECRET_USER", turn_id="f" * 32)

    entries = _logs(timing_logs)
    retries = sorted((entry for entry in entries if entry["span"] == "retry"), key=lambda entry: entry["at_ms"])
    assert [(entry["attempt"], entry["outcome"], entry["model_seq"]) for entry in retries] == [
        (1, "repeated", 1),
        (2, "exhausted", 2),
    ]
    assert all(entry["retry_kind"] == "tool_validation" and entry["tool"] == "lookup" for entry in retries)
    assert all(entry["max_retries"] == 1 for entry in retries)
    assert retries[0]["retry_cause"] == retries[1]["retry_cause"] == "validation_error"
    models = [entry for entry in entries if entry["span"] == "model_request"]
    assert [entry["seq"] for entry in models] == [1, 2]
    assert models[1]["retry_inputs"] == 1
    turn = next(entry for entry in entries if entry["span"] == "turn")
    assert turn["status"] == "error"
    assert turn["error_kind"] == "tool_retry_exhausted"
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_multiple_tool_errors_are_distinct_from_regeneration_and_switch_is_unconfirmed(
    tmp_path: Path, timing_logs: list[str]
) -> None:
    toolset = FunctionToolset()

    @toolset.tool_plain
    async def first(value: str):
        return "SECRET_FIRST"

    @toolset.tool_plain
    async def second(value: str):
        return "SECRET_SECOND"

    llm = ScriptedModel(
        [
            reply("", (call("c1", "first", {}), call("c2", "second", {}))),
            reply("SECRET_REPLY", ()),
        ]
    )
    session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    assert await session.run_turn("SECRET_USER", turn_id="1" * 33) == "SECRET_REPLY"
    entries = _logs(timing_logs)
    retries = [entry for entry in entries if entry["span"] == "retry"]
    assert sorted(entry["tool"] for entry in retries) == ["first", "second"]
    assert all(entry["attempt"] == 1 and entry["outcome"] == "unconfirmed" for entry in retries)
    models = [entry for entry in entries if entry["span"] == "model_request"]
    assert [entry["seq"] for entry in models] == [1, 2]
    assert models[1]["retry_inputs"] == 2
    assert sum(1 for entry in models if "retry_inputs" in entry) == 1
    _assert_redacted(timing_logs)

    timing_logs.clear()
    switch_llm = ScriptedModel(
        [
            reply("", (call("c3", "first", {}),)),
            reply("", (call("c4", "second", {"value": "SECRET_ARG"}),)),
            reply("SECRET_REPLY", ()),
        ]
    )
    switch_session = ForegroundSession(
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        switch_llm,
        HistoryStore(tmp_path / "context.json"),
        toolsets=(toolset,),
    )
    assert await switch_session.run_turn("SECRET_USER", turn_id="2" * 33) == "SECRET_REPLY"
    switch_entries = _logs(timing_logs)
    retry = next(entry for entry in switch_entries if entry["span"] == "retry")
    assert retry["tool"] == "first"
    assert retry["outcome"] == "unconfirmed"
    assert not any(entry["span"] == "retry" and entry["outcome"] == "recovered" for entry in switch_entries)
    switch_models = [entry for entry in switch_entries if entry["span"] == "model_request"]
    assert [entry["seq"] for entry in switch_models] == [1, 2, 3]
    assert [entry.get("retry_inputs") for entry in switch_models] == [None, 1, None]
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_output_validation_retry_recovers_and_exhausts(tmp_path: Path, timing_logs: list[str]) -> None:
    from pydantic_ai import Agent
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    agent = Agent(
        ScriptedModel(
            [
                reply("", (call("o1", "final_result", {"response": "nope"}),)),
                reply("", (call("o2", "final_result", {"response": 42}),)),
            ]
        ),
        output_type=int,
    )
    agent.instrument = timing.INSTRUMENTATION
    result = await agent.run(
        "SECRET_USER",
        capabilities=[timing.supplement()],
        metadata=timing.span_metadata(actor="foreground", request_id="3" * 33),
    )
    assert result.output == 42
    entries = _logs(timing_logs)
    models = [entry for entry in entries if entry["span"] == "model_request"]
    assert [entry["seq"] for entry in models] == [1, 2]
    assert models[1]["retry_inputs"] == 1
    assert models[1]["retry_cause"] == "validation_error"
    assert all("input_tokens" in entry and "output_tokens" in entry for entry in models)
    retry = next(entry for entry in entries if entry["span"] == "retry")
    assert retry["retry_kind"] == "output_validation"
    assert retry["retry_cause"] == "validation_error"
    assert retry["attempt"] == 1
    assert retry["max_retries"] == 1
    assert retry["outcome"] == "recovered"
    assert retry["model_seq"] == 1
    assert retry["request_id"] == "3" * 33
    _assert_redacted(timing_logs)

    timing_logs.clear()
    exhausting = Agent(
        ScriptedModel(
            [
                reply("", (call("o3", "final_result", {"response": "nope"}),)),
                reply("", (call("o4", "final_result", {"response": "still-nope"}),)),
            ]
        ),
        output_type=int,
    )
    exhausting.instrument = timing.INSTRUMENTATION
    with pytest.raises(UnexpectedModelBehavior):
        await exhausting.run(
            "SECRET_USER",
            capabilities=[timing.supplement()],
            metadata=timing.span_metadata(actor="foreground", request_id="4" * 33),
        )
    exhaust_entries = _logs(timing_logs)
    retries = sorted((entry for entry in exhaust_entries if entry["span"] == "retry"), key=lambda entry: entry["at_ms"])
    assert [(entry["attempt"], entry["outcome"]) for entry in retries] == [(1, "repeated"), (2, "exhausted")]
    assert retries[0]["retry_cause"] == "validation_error"
    assert retries[1]["retry_cause"] == "unknown"
    assert all(entry["max_retries"] == 1 for entry in retries)
    _assert_redacted(timing_logs)


@pytest.mark.anyio
async def test_worker_output_validation_retry_is_correlated_and_cancelled_validation_is_marked(
    tmp_path: Path, timing_logs: list[str]
) -> None:
    settings = _settings(tmp_path)
    harness = AgentHarness(settings, FakeSandbox())
    bus = EventBus(tmp_path / "app.db")
    store = SQLiteJobStore(tmp_path / "app.db")
    await bus.start()
    manager = BackgroundWorkerManager(
        bus.publish,
        harness,
        ScriptedModel([ModelResponse(parts=[]), reply("SECRET_WORKER_OUTPUT", ())]),
        jobs=store,
    )
    job = await store.create_job("5" * 33, {"prompt": "SECRET_WORKER_PROMPT", "timeout_sec": None}, status="running")
    try:
        await manager._run(job)
    finally:
        await store.close()
        await bus.close()
    entries = _logs(timing_logs)
    worker_models = [entry for entry in entries if entry["span"] == "model_request" and entry.get("actor") == "worker"]
    assert [entry["seq"] for entry in worker_models] == [1, 2]
    assert worker_models[1]["retry_inputs"] == 1
    assert worker_models[1]["retry_cause"] == "no_output"
    retry = next(entry for entry in entries if entry["span"] == "retry")
    assert retry["retry_kind"] == "output_validation"
    assert retry["retry_cause"] == "no_output"
    assert retry["outcome"] == "recovered"
    assert retry["model_seq"] == 1
    assert retry["actor"] == "worker"
    assert retry["worker_id"] == worker_models[0]["worker_id"]
    assert retry["request_id"] == worker_models[0]["request_id"]
    _assert_redacted(timing_logs)

    timing_logs.clear()
    store2 = SQLiteJobStore(tmp_path / "app2.db")
    bus2 = EventBus(tmp_path / "app2.db")
    await bus2.start()
    exhaust_manager = BackgroundWorkerManager(
        bus2.publish,
        harness,
        ScriptedModel([ModelResponse(parts=[]), ModelResponse(parts=[])]),
        jobs=store2,
    )
    job2 = await store2.create_job("6" * 33, {"prompt": "SECRET_WORKER_PROMPT", "timeout_sec": None}, status="running")
    try:
        await exhaust_manager._run(job2)
    finally:
        await store2.close()
        await bus2.close()
    exhaust_entries = _logs(timing_logs)
    retries = sorted((entry for entry in exhaust_entries if entry["span"] == "retry"), key=lambda entry: entry["at_ms"])
    assert [(entry["attempt"], entry["outcome"]) for entry in retries] == [(1, "repeated"), (2, "exhausted")]
    worker = next(entry for entry in exhaust_entries if entry["span"] == "worker")
    assert worker["status"] == "failed"
    assert worker["error_kind"] == "output_retry_exhausted"
    _assert_redacted(timing_logs)

    timing_logs.clear()
    toolset = FunctionToolset()

    @toolset.tool_plain
    async def lookup(query: str):
        return "SECRET_TOOL_OUTPUT"

    class SlowRetryModel(ScriptedModel):
        def __init__(self):
            super().__init__([])
            self.entered = asyncio.Event()
            self.respond_calls = 0
            self.respond.side_effect = self._respond

        async def _respond(self, snapshot, **kwargs):
            self.respond_calls += 1
            if self.respond_calls == 1:
                return reply("", (call("s1", "lookup", {}),))
            self.entered.set()
            await asyncio.sleep(1)
            return reply("SECRET_REPLY", ())

    slow = SlowRetryModel()
    session = ForegroundSession(
        harness,
        slow,
        HistoryStore(tmp_path / "context2.json"),
        toolsets=(toolset,),
    )
    task = asyncio.create_task(session.run_turn("SECRET_USER", turn_id="7" * 33))
    await asyncio.wait_for(slow.entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancelled_entries = _logs(timing_logs)
    retry = next(entry for entry in cancelled_entries if entry["span"] == "retry")
    assert retry["outcome"] == "cancelled"
    assert retry["retry_kind"] == "tool_validation"
    assert retry["tool"] == "lookup"
    cancelled_model = next(
        entry for entry in cancelled_entries if entry["span"] == "model_request" and entry["seq"] == 2
    )
    assert cancelled_model["status"] == "cancelled"
    assert cancelled_model["retry_inputs"] == 1
    _assert_redacted(timing_logs)


def test_error_classification_avoids_exception_text() -> None:
    from pydantic_ai.exceptions import ModelRateLimitError, UnexpectedModelBehavior

    assert timing.classify_error(ModelRateLimitError("m", "SECRET_PROVIDER_ERROR")) == "rate_limit"
    assert (
        timing.classify_error(UnexpectedModelBehavior("Exceeded maximum output retries (2)"))
        == "output_retry_exhausted"
    )
    assert (
        timing.classify_error(UnexpectedModelBehavior("Tool 'x' exceeded max retries count of 1"))
        == "tool_retry_exhausted"
    )
    assert timing.classify_error(TimeoutError("SECRET_PROVIDER_ERROR")) == "timeout"
    assert timing.classify_error(RuntimeError("SECRET_PROVIDER_ERROR")) == "other"
