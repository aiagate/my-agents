"""Scheduler registration/firing and heartbeat change detection."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from my_agents.bus import EventBus, HeartbeatEvent, ScheduledTaskEvent
from my_agents.llm import LLMResponse
from my_agents.sessions import AgentScheduler, HeartbeatMonitor


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


@pytest.fixture
async def scheduler(bus: EventBus) -> AsyncIterator[AgentScheduler]:
    instance = AgentScheduler(bus)
    instance.start()
    yield instance
    instance.stop()


@pytest.mark.anyio
async def test_cron_interval_once_registration_and_removal(scheduler: AgentScheduler) -> None:
    assert scheduler.add_cron_job("cron", hour=3, prompt="daily") == "cron"
    assert scheduler.add_interval_job("interval", seconds=60, prompt="tick") == "interval"
    run_at = datetime.now(UTC) + timedelta(hours=1)
    assert scheduler.add_once_job("once", run_at, "ping") == "once"

    assert {job.id for job in scheduler.list_jobs()} == {"cron", "interval", "once"}

    scheduler.remove_job("cron")
    assert {job.id for job in scheduler.list_jobs()} == {"interval", "once"}

    with pytest.raises(ValueError):
        scheduler.add_interval_job("bad", seconds=0)


@pytest.mark.anyio
async def test_default_replace_existing_allows_same_id(scheduler: AgentScheduler) -> None:
    scheduler.add_interval_job("daily_consolidation", seconds=60, prompt="v1")
    scheduler.add_interval_job("daily_consolidation", seconds=60, prompt="v2")
    scheduler.add_interval_job("heartbeat", seconds=30, prompt="beat")
    scheduler.add_cron_job("heartbeat", hour=4, prompt="beat again")

    jobs = {job.id: job for job in scheduler.list_jobs()}
    assert set(jobs) == {"daily_consolidation", "heartbeat"}
    assert jobs["daily_consolidation"].trigger.interval.total_seconds() == 60


@pytest.mark.anyio
async def test_once_job_fires_and_publishes_event(bus: EventBus) -> None:
    scheduler = AgentScheduler(bus)
    scheduler.start()
    try:
        run_at = datetime.now(UTC) + timedelta(milliseconds=100)
        scheduler.add_once_job("once", run_at, "ping", {"n": 1})

        event = await asyncio.wait_for(bus.next_event(), timeout=5)
        assert isinstance(event, ScheduledTaskEvent)
        assert (event.job_id, event.prompt, event.payload) == ("once", "ping", {"n": 1})
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_interval_job_fires(bus: EventBus) -> None:
    scheduler = AgentScheduler(bus)
    scheduler.start()
    try:
        scheduler.add_interval_job("tick", seconds=1, prompt="tick")

        event = await asyncio.wait_for(bus.next_event(), timeout=5)
        assert isinstance(event, ScheduledTaskEvent)
        assert (event.job_id, event.prompt) == ("tick", "tick")
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_callback_job_invokes_callback(bus: EventBus) -> None:
    scheduler = AgentScheduler(bus)
    scheduler.start()
    fired = asyncio.Event()
    calls: list[str] = []

    def callback():
        calls.append("hit")
        fired.set()

    try:
        scheduler.add_interval_job("cb", seconds=1, callback=callback)
        await asyncio.wait_for(fired.wait(), timeout=5)
        assert calls == ["hit"]
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_multiple_instances_do_not_collide(tmp_path: Path, bus: EventBus) -> None:
    first = AgentScheduler(bus, db_path=tmp_path / "first.db")
    second = AgentScheduler(bus, db_path=tmp_path / "second.db")
    first.start()
    second.start()
    try:
        first.add_cron_job("daily_consolidation", hour=2)
        second.add_cron_job("daily_consolidation", hour=3)

        assert [job.id for job in first.list_jobs()] == ["daily_consolidation"]
        assert [job.id for job in second.list_jobs()] == ["daily_consolidation"]
    finally:
        first.stop()
        second.stop()

    memory_a, memory_b = AgentScheduler(bus), AgentScheduler(bus)
    memory_a.start()
    memory_b.start()
    try:
        memory_a.add_interval_job("heartbeat", seconds=30)
        memory_b.add_interval_job("heartbeat", seconds=60)
        assert memory_a.list_jobs()[0].trigger.interval.total_seconds() == 30
        assert memory_b.list_jobs()[0].trigger.interval.total_seconds() == 60
    finally:
        memory_a.stop()
        memory_b.stop()


class FakeLLM:
    def __init__(self, summary: str = "summarized") -> None:
        self.summary = summary
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(content=self.summary, tool_calls=())


@pytest.mark.anyio
async def test_heartbeat_notifies_only_on_change(bus: EventBus) -> None:
    values = iter(["alpha\nbeta", "alpha\nbeta", "alpha\ngamma"])
    monitor = HeartbeatMonitor(bus, lambda: next(values))

    assert await monitor.check_once() is None
    assert await monitor.check_once() is None

    event = await monitor.check_once()
    assert isinstance(event, HeartbeatEvent)
    assert event.summary == "alpha\ngamma"
    assert "-beta" in event.diff
    assert "+gamma" in event.diff

    published = await asyncio.wait_for(bus.next_event(), timeout=2)
    assert published == event


@pytest.mark.anyio
async def test_heartbeat_optional_llm_classification(bus: EventBus) -> None:
    values = iter(["one", "two"])
    llm = FakeLLM("meaningful change")
    monitor = HeartbeatMonitor(bus, lambda: next(values), llm=llm, model="light")

    assert await monitor.check_once() is None
    event = await monitor.check_once()

    assert event is not None
    assert event.summary == "meaningful change"
    assert len(llm.calls) == 1
    assert "-one" in llm.calls[0][-1]["content"]
    assert "+two" in llm.calls[0][-1]["content"]


@pytest.mark.anyio
async def test_heartbeat_supports_async_check(bus: EventBus) -> None:
    values = iter(["before", "after"])

    async def check():
        return next(values)

    monitor = HeartbeatMonitor(bus, check)

    assert await monitor.check_once() is None
    event = await monitor.check_once()
    assert event is not None
    assert event.summary == "after"
