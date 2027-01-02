"""Scheduler registration and firing."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from my_agents.events import EventBus, ScheduledTaskEvent
from my_agents.scheduling import (
    DEFAULT_JOBSTORE,
    AgentScheduler,
    DailySchedule,
    ScheduleCheck,
    ScheduleUpdate,
)
from my_agents.scheduling import _fire as fire


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


@pytest.fixture
async def scheduler(bus: EventBus) -> AsyncIterator[AgentScheduler]:
    instance = AgentScheduler(bus.publish)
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
    scheduler = AgentScheduler(bus.publish)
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
    scheduler = AgentScheduler(bus.publish)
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
    scheduler = AgentScheduler(bus.publish)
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
    first = AgentScheduler(bus.publish, db_path=tmp_path / "first.db")
    second = AgentScheduler(bus.publish, db_path=tmp_path / "second.db")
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

    memory_a, memory_b = AgentScheduler(bus.publish), AgentScheduler(bus.publish)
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
    await fire("unregistered", "job", "prompt", {}, True, DEFAULT_JOBSTORE)
    await fire("unregistered", "job", "prompt", {}, False, DEFAULT_JOBSTORE)
    await fire(scheduler._key, "missing-callback", "prompt", {}, True, DEFAULT_JOBSTORE)

    assert [job.id for job in scheduler.list_jobs()] == []


@pytest.mark.anyio
async def test_restart_keeps_user_jobs_while_builtins_are_transient(tmp_path: Path, bus: EventBus) -> None:
    db_path = tmp_path / "scheduler.db"
    first = AgentScheduler(bus.publish, db_path=db_path)
    first.start()
    try:
        # The user owns these ids in the persistent store.
        first.add_cron_job("daily_consolidation", hour=1, prompt="mine")
        first.add_interval_job("heartbeat", seconds=120, prompt="mine")
    finally:
        first.stop()

    second = AgentScheduler(bus.publish, db_path=db_path)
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
async def test_callbacks_are_scoped_by_jobstore(tmp_path: Path, bus: EventBus) -> None:
    db_path = tmp_path / "scheduler.db"
    calls: list[str] = []
    first = AgentScheduler(bus.publish, db_path=db_path)
    first.start()
    try:
        first.add_interval_job("heartbeat", seconds=120, prompt="mine")
        first.add_interval_job("heartbeat", seconds=60, callback=lambda: calls.append("builtin"), builtin=True)

        assert {job.id for job in first.list_jobs(builtin=False)} == {"heartbeat"}

        await fire(first._key, "heartbeat", "", {}, True, DEFAULT_JOBSTORE)
        assert calls == []
        await fire(first._key, "heartbeat", "", {}, True, "builtin")
        assert calls == ["builtin"]
    finally:
        first.stop()


class _ScriptedSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path: Path | None = Path("/vault")

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[str, int]] = []

    async def execute(self, command: str, timeout_sec: int):
        self.calls.append((command, timeout_sec))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.anyio
async def test_preflight_check_skips_silent_triggers_on_output_and_reports_failures(bus: EventBus) -> None:
    from my_agents.execution import BashResult
    from my_agents.scheduling import DailySchedule, IntervalSchedule, ScheduleCheck

    sandbox = _ScriptedSandbox(
        [
            BashResult(stdout="   \n", stderr="debug", exit_code=0, timed_out=False, duration_ms=1),
            BashResult(stdout="東京 降水確率 60%\n", stderr="", exit_code=0, timed_out=False, duration_ms=1),
            BashResult(stdout="", stderr="HTTPError: 503", exit_code=1, timed_out=False, duration_ms=1),
            BashResult(stdout="", stderr="", exit_code=-1, timed_out=True, duration_ms=5000),
            RuntimeError("container daemon down"),
        ]
    )
    scheduler = AgentScheduler(bus.publish, bash=sandbox)
    scheduler.start()
    try:
        check = ScheduleCheck(command="python3 /workspace/checks/rain.py", timeout_sec=15)
        scheduler.save_schedule(
            DailySchedule(job_id="rain", hour=7, prompt="雨なら傘を知らせて", check=check),
            replace_existing=False,
        )
        scheduler.save_schedule(
            IntervalSchedule(job_id="feed", interval_minutes=30, prompt="新着を要約して", check=check),
            replace_existing=False,
        )
        [rain_job] = [j for j in scheduler.list_jobs() if j.id == "rain"]
        [feed_job] = [j for j in scheduler.list_jobs() if j.id == "feed"]
        assert feed_job.trigger.interval.total_seconds() == 1800

        # 1. exit 0 + empty stdout -> silent skip (no event published)
        await fire(*rain_job.args)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bus.next_event(), timeout=0.05)

        # 2. exit 0 + stdout -> fires with check_output and preserves stored job payload
        await fire(*rain_job.args)
        matched = await asyncio.wait_for(bus.next_event(), timeout=1)
        assert isinstance(matched, ScheduledTaskEvent)
        assert matched.payload == {"check_output": "東京 降水確率 60%"}
        assert rain_job.args[3]["check"] == {"command": "python3 /workspace/checks/rain.py", "timeout_sec": 15}

        # 3. exit 1 -> check_failed (never swallowed as silent)
        await fire(*rain_job.args)
        failed = await asyncio.wait_for(bus.next_event(), timeout=1)
        assert isinstance(failed, ScheduledTaskEvent)
        assert failed.payload["check_failed"] is True
        assert failed.payload["exit_code"] == 1
        assert failed.payload["check_stderr"] == "HTTPError: 503"

        # 4. timeout -> check_failed
        await fire(*rain_job.args)
        timed_out = await asyncio.wait_for(bus.next_event(), timeout=1)
        assert isinstance(timed_out, ScheduledTaskEvent)
        assert timed_out.payload["check_failed"] is True
        assert timed_out.payload["timed_out"] is True

        # 5. sandbox crash -> check_failed
        await fire(*rain_job.args)
        crashed = await asyncio.wait_for(bus.next_event(), timeout=1)
        assert isinstance(crashed, ScheduledTaskEvent)
        assert crashed.payload["check_failed"] is True
        assert "RuntimeError: container daemon down" in crashed.payload["check_error"]

        assert sandbox.calls == [("python3 /workspace/checks/rain.py", 15)] * 5
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_preflight_check_requires_sandbox(bus: EventBus) -> None:
    from my_agents.scheduling import DailySchedule, ScheduleCheck

    scheduler = AgentScheduler(bus.publish)
    scheduler.start()
    try:
        with pytest.raises(ValueError, match="sandbox"):
            scheduler.save_schedule(
                DailySchedule(
                    job_id="rain",
                    hour=7,
                    prompt="通知",
                    check=ScheduleCheck(command="echo hi", timeout_sec=10),
                ),
                replace_existing=False,
            )
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_update_and_delete_schedule_preserve_fields_and_empty_missing(bus: EventBus) -> None:
    sandbox = _ScriptedSandbox([])
    scheduler = AgentScheduler(bus.publish, bash=sandbox)
    scheduler.start()
    try:
        scheduler.add_cron_job("heartbeat", hour=4, callback=lambda: None, builtin=True)
        check = ScheduleCheck(command="echo rain", timeout_sec=10)
        scheduler.save_schedule(
            DailySchedule(job_id="rain", hour=7, minute=5, prompt="旧い指示", check=check),
            replace_existing=False,
        )
        [before] = scheduler.schedule_payloads(builtin=False)

        assert scheduler.update_schedule(ScheduleUpdate(job_id="rain", prompt="新しい指示")) == "rain"
        [after] = scheduler.schedule_payloads(builtin=False)
        assert after["prompt"] == "新しい指示"
        assert after["trigger"] == before["trigger"]
        assert after["check"] == before["check"]
        assert after["next_run_time"] == before["next_run_time"]

        with pytest.raises(LookupError):
            scheduler.update_schedule(ScheduleUpdate(job_id="missing", prompt="作らない"))
        with pytest.raises(LookupError):
            scheduler.update_schedule(ScheduleUpdate(job_id="heartbeat", prompt="組み込みは変更しない"))
        assert [item["job_id"] for item in scheduler.schedule_payloads(builtin=False)] == ["rain"]
        [builtin] = scheduler.schedule_payloads(builtin=True)
        assert builtin["job_id"] == "heartbeat" and "prompt" not in builtin

        assert scheduler.delete_schedule("rain") is True
        assert scheduler.delete_schedule("rain") is False
        assert scheduler.delete_schedule("heartbeat") is False
        assert scheduler.schedule_payloads(builtin=False) == []
        assert [job.id for job in scheduler.list_jobs(builtin=True)] == ["heartbeat"]
    finally:
        scheduler.stop()


@pytest.mark.anyio
async def test_update_schedule_replaces_trigger_or_check_when_explicit(bus: EventBus) -> None:
    sandbox = _ScriptedSandbox([])
    scheduler = AgentScheduler(bus.publish, bash=sandbox)
    scheduler.start()
    try:
        scheduler.save_schedule(
            DailySchedule(
                job_id="feed",
                hour=7,
                prompt="要約",
                check=ScheduleCheck(command="echo new", timeout_sec=5),
            ),
            replace_existing=False,
        )
        scheduler.update_schedule(ScheduleUpdate(job_id="feed", interval_minutes=30, check=None))
        [updated] = scheduler.schedule_payloads(builtin=False)
        assert updated["prompt"] == "要約"
        assert updated["trigger"].startswith("interval[")
        assert "0:30:00" in updated["trigger"]
        assert "check" not in updated

        with pytest.raises(ValueError, match="one of"):
            scheduler.update_schedule(ScheduleUpdate(job_id="feed", hour=8, interval_minutes=10))
        with pytest.raises(ValueError, match="minute requires hour"):
            scheduler.update_schedule(ScheduleUpdate(job_id="feed", minute=10))
        scheduler.remove_job("feed")
        assert scheduler.schedule_payloads(builtin=False) == []
    finally:
        scheduler.stop()
