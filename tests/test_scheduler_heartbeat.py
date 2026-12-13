"""Scheduler registration/firing and heartbeat change detection."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from my_agents.bus import EventBus, HeartbeatEvent, ScheduledTaskEvent
from my_agents.llm import LLMResponse
from my_agents.main import _vault_snapshot
from my_agents.memory import Vault
from my_agents.sessions import AgentScheduler, HeartbeatMonitor
from my_agents.sessions.scheduler import _fire as fire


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


@pytest.mark.anyio
async def test_cron_job_rejects_invalid_arguments(scheduler: AgentScheduler) -> None:
    with pytest.raises(ValueError):
        scheduler.add_cron_job("bad-hour", hour=24)
    with pytest.raises(ValueError):
        scheduler.add_cron_job("bad-minute", hour=3, minute=60)
    with pytest.raises(ValueError):
        scheduler.add_cron_job("  ", hour=3)


@pytest.mark.anyio
async def test_fire_skips_missing_service_and_callback(scheduler: AgentScheduler) -> None:
    # A job can fire after a restart, before its service or callback is back.
    await fire("unregistered", "job", "prompt", {}, True)
    await fire("unregistered", "job", "prompt", {}, False)
    await fire(scheduler._key, "missing-callback", "prompt", {}, True)

    assert [job.id for job in scheduler.list_jobs()] == []


@pytest.mark.anyio
async def test_restart_keeps_user_jobs_while_builtins_are_transient(tmp_path: Path, bus: EventBus) -> None:
    db_path = tmp_path / "scheduler.db"
    first = AgentScheduler(bus, db_path=db_path)
    first.start()
    try:
        # The user owns these ids in the persistent store.
        first.add_cron_job("daily_consolidation", hour=1, prompt="mine")
        first.add_interval_job("heartbeat", seconds=120, prompt="mine")
    finally:
        first.stop()

    second = AgentScheduler(bus, db_path=db_path)
    second.start()
    try:
        second.add_cron_job("daily_consolidation", hour=3, callback=lambda: None, builtin=True)
        second.add_interval_job("heartbeat", seconds=30, callback=lambda: None, builtin=True)

        user = {job.id: job for job in second.list_jobs(builtin=False)}
        assert set(user) == {"daily_consolidation", "heartbeat"}
        assert "hour='1'" in str(user["daily_consolidation"].trigger)
        assert user["heartbeat"].trigger.interval.total_seconds() == 120
        assert all(job.args[2] == "mine" and job.args[4] is False for job in user.values())

        builtin = {job.id: job for job in second.list_jobs(builtin=True)}
        assert set(builtin) == {"daily_consolidation", "heartbeat"}
        assert "hour='3'" in str(builtin["daily_consolidation"].trigger)
        assert builtin["heartbeat"].trigger.interval.total_seconds() == 30
    finally:
        second.stop()


@pytest.mark.anyio
async def test_legacy_persisted_harness_jobs_are_dropped_and_never_refire(tmp_path: Path, bus: EventBus) -> None:
    db_path = tmp_path / "scheduler.db"
    old_calls: list[str] = []
    first = AgentScheduler(bus, db_path=db_path)
    first.start()
    try:
        # Older versions persisted harness callbacks in the user store.
        first.add_interval_job("heartbeat", seconds=60, callback=lambda: old_calls.append("old"))
        legacy = first.list_jobs()[0]
        legacy.modify(args=legacy.args[:5])
        first.add_interval_job("custom", seconds=120, callback=lambda: None)
        first.add_cron_job("daily_consolidation", hour=3, prompt="old prompt")
    finally:
        first.stop()

    new_calls: list[str] = []
    second = AgentScheduler(bus, db_path=db_path)
    second.start()
    try:
        second.add_interval_job("heartbeat", seconds=60, callback=lambda: new_calls.append("new"), builtin=True)

        # The legacy callback row is gone; the prompt-based user row survives.
        assert {job.id for job in second.list_jobs(builtin=False)} == {"daily_consolidation", "custom"}

        # A default-store fire cannot reach the built-in callback, so it cannot
        # double-fire next to the memory-store job.
        await fire(second._key, "heartbeat", "", {}, True)
        assert new_calls == [] and old_calls == []
        await fire(second._key, "heartbeat", "", {}, True, "builtin")
        assert new_calls == ["new"]
    finally:
        second.stop()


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


@pytest.mark.anyio
async def test_heartbeat_tracks_only_mounted_notes(tmp_path: Path, bus: EventBus) -> None:
    vault = Vault(tmp_path / "vault")
    vault.ensure_initialized(create_prompt_notes=True)
    monitor = HeartbeatMonitor(bus, lambda: _vault_snapshot(vault))
    assert await monitor.check_once() is None

    for name in ("PROACTIVE_PREFERENCES.md", "90_templates/a.md", "99_archive/a.md", "00_inbox/sub/a.md"):
        path = vault.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("hidden")
    assert await monitor.check_once() is None

    for name in ("00_inbox/a.md", "01_handoffs/b.md", "10_memory/daily/c.md", "MEMORY.md"):
        (vault.root / name).write_text("abc")
    event = await monitor.check_once()
    assert event is not None
    assert event.added == ["00_inbox/a.md", "01_handoffs/b.md", "10_memory/daily/c.md", "MEMORY.md"]
    assert not event.summary and not event.diff

    (vault.root / "00_inbox/a.md").write_text("edited")
    (vault.root / "01_handoffs/b.md").unlink()
    event = await monitor.check_once()
    assert event is not None
    assert event.modified == ["00_inbox/a.md"]
    assert event.removed == ["01_handoffs/b.md"]
    assert not event.added
