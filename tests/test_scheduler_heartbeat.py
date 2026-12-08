"""Scheduler persistence/firing and two-stage heartbeat filtering."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from my_agents.bus import Event, EventBus, HeartbeatEvent, ScheduledTaskEvent
from my_agents.llm import LLMResponse
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sessions.scheduler import (
    HEARTBEAT_RESPONSE_FORMAT,
    HeartbeatCheckResult,
    HeartbeatMonitor,
    SchedulerService,
)


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    result = await instance.start()
    assert isinstance(result, Ok)
    yield instance
    await instance.close()


def _started_service(db_path: Path, bus: EventBus) -> SchedulerService:
    service = SchedulerService(db_path, bus)
    assert isinstance(service.start(), Ok)
    return service


@pytest.mark.anyio
async def test_jobs_are_restored_from_sqlite(tmp_path: Path, bus: EventBus) -> None:
    db_path = tmp_path / "scheduler.db"
    first = _started_service(db_path, bus)
    try:
        run_at = datetime.now(UTC) + timedelta(hours=1)
        assert isinstance(first.schedule_once("once", run_at, "ping"), Ok)
        assert isinstance(first.schedule_cron("cron", hour=3, prompt="daily"), Ok)
    finally:
        first.stop()
        await asyncio.sleep(0)

    second = _started_service(db_path, bus)
    try:
        jobs = second.list_jobs()
        assert isinstance(jobs, Ok)
        assert {job.job_id for job in jobs.value} == {"once", "cron"}
        assert all(job.next_run_time is not None for job in jobs.value)
    finally:
        second.stop()
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_schedule_once_fires_and_publishes_event(
    tmp_path: Path, bus: EventBus
) -> None:
    service = _started_service(tmp_path / "scheduler.db", bus)
    try:
        run_at = datetime.now(UTC) + timedelta(milliseconds=150)
        scheduled = service.schedule_once("once", run_at, "ping", {"n": 1})
        assert isinstance(scheduled, Ok)
        event = await asyncio.wait_for(bus.next_event(), timeout=5)
    finally:
        service.stop()
        await asyncio.sleep(0)

    assert isinstance(event, ScheduledTaskEvent)
    assert event.job_id == "once"
    assert event.prompt == "ping"
    assert event.payload == {"n": 1}


@pytest.mark.anyio
async def test_remove_job_and_invalid_interval(tmp_path: Path, bus: EventBus) -> None:
    service = _started_service(tmp_path / "scheduler.db", bus)
    try:
        assert isinstance(service.schedule_cron("cron", hour=3, prompt="daily"), Ok)
        assert isinstance(service.remove_job("cron"), Ok)
        missing = service.remove_job("cron")
        assert isinstance(missing, Err)
        assert missing.error.code == "job_not_found"

        invalid = service.schedule_interval("bad", seconds=0, callback_key="noop")
        assert isinstance(invalid, Err)
        assert invalid.error.code == "invalid_schedule"

        jobs = service.list_jobs()
        assert isinstance(jobs, Ok)
        assert jobs.value == []
    finally:
        service.stop()
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_schedule_cron_callback_fires_and_restores(
    tmp_path: Path, bus: EventBus
) -> None:
    db_path = tmp_path / "scheduler.db"
    fired = asyncio.Event()

    async def tick() -> None:
        fired.set()

    first = _started_service(db_path, bus)
    try:
        first.register_callback("tick", tick)
        scheduled = first.schedule_cron_callback(
            "cron-callback", hour=4, minute=30, callback_key="tick"
        )
        assert isinstance(scheduled, Ok)
        scheduler = first._scheduler
        assert scheduler is not None
        # Cron granularity is a minute, so fire the stored job now.
        scheduler.modify_job("cron-callback", next_run_time=datetime.now(UTC))
        await asyncio.wait_for(fired.wait(), timeout=5)
    finally:
        first.stop()
        await asyncio.sleep(0)

    second = _started_service(db_path, bus)
    try:
        second.register_callback("tick", tick)
        jobs = second.list_jobs()
        assert isinstance(jobs, Ok)
        assert [job.job_id for job in jobs.value] == ["cron-callback"]
        scheduler = second._scheduler
        assert scheduler is not None
        fired.clear()
        scheduler.modify_job("cron-callback", next_run_time=datetime.now(UTC))
        await asyncio.wait_for(fired.wait(), timeout=5)
    finally:
        second.stop()
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_schedule_cron_callback_rejects_invalid_arguments(
    tmp_path: Path, bus: EventBus
) -> None:
    service = _started_service(tmp_path / "scheduler.db", bus)
    try:
        blank_job = service.schedule_cron_callback(" ", hour=3, callback_key="tick")
        blank_callback = service.schedule_cron_callback(
            "cron", hour=3, callback_key="  "
        )
        bad_hour = service.schedule_cron_callback("cron", hour=24, callback_key="tick")
        bad_minute = service.schedule_cron_callback(
            "cron", hour=3, minute=60, callback_key="tick"
        )
        for rejected in (blank_job, blank_callback, bad_hour, bad_minute):
            assert isinstance(rejected, Err)
            assert rejected.error.code == "invalid_schedule"

        jobs = service.list_jobs()
        assert isinstance(jobs, Ok)
        assert jobs.value == []
    finally:
        service.stop()
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_replace_existing_false_rejects_existing_job(
    tmp_path: Path, bus: EventBus
) -> None:
    service = _started_service(tmp_path / "scheduler.db", bus)
    try:
        run_at = datetime.now(UTC) + timedelta(hours=1)
        assert isinstance(service.schedule_once("once", run_at, "ping"), Ok)
        duplicate_once = service.schedule_once(
            "once", run_at, "pong", replace_existing=False
        )
        assert isinstance(duplicate_once, Err)
        assert duplicate_once.error.code == "job_already_exists"

        assert isinstance(service.schedule_cron("cron", hour=3, prompt="daily"), Ok)
        duplicate_cron = service.schedule_cron(
            "cron", hour=4, prompt="weekly", replace_existing=False
        )
        assert isinstance(duplicate_cron, Err)
        assert duplicate_cron.error.code == "job_already_exists"
    finally:
        service.stop()
        await asyncio.sleep(0)


class ScriptedProbe:
    def __init__(self, snapshots: list[str]) -> None:
        self._snapshots = snapshots
        self.calls = 0

    async def __call__(self) -> Result[str, AppError]:
        index = min(self.calls, len(self._snapshots) - 1)
        self.calls += 1
        return Ok(self._snapshots[index])


class ScriptedLLM:
    def __init__(self, responses: list[Result[LLMResponse, AppError]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "response_format": response_format,
                "model": model,
            }
        )
        return self._responses.pop(0)


def _classification(payload: object) -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=json.dumps(payload), tool_calls=()))


async def _has_event(bus: EventBus) -> bool:
    try:
        await asyncio.wait_for(bus.next_event(), timeout=0.05)
    except TimeoutError:
        return False
    return True


@pytest.mark.anyio
async def test_heartbeat_is_silent_when_snapshot_is_unchanged(
    bus: EventBus,
) -> None:
    llm = ScriptedLLM([])
    monitor = HeartbeatMonitor(
        bus, ScriptedProbe(["state-a", "state-a"]), llm_client=llm
    )

    baseline = await monitor.check()
    unchanged = await monitor.check()

    assert isinstance(baseline, Ok)
    assert isinstance(unchanged, Ok)
    assert baseline.value == HeartbeatCheckResult(False, False, "", "")
    assert unchanged.value == HeartbeatCheckResult(False, False, "", "")
    assert llm.calls == []
    assert not await _has_event(bus)


@pytest.mark.anyio
async def test_heartbeat_classifier_noise_does_not_notify(bus: EventBus) -> None:
    llm = ScriptedLLM([_classification({"should_notify": False, "summary": "trivial"})])
    monitor = HeartbeatMonitor(
        bus, ScriptedProbe(["a", "b"]), llm_client=llm, light_model="light"
    )

    baseline = await monitor.check()
    changed = await monitor.check()

    assert isinstance(baseline, Ok)
    assert isinstance(changed, Ok)
    assert changed.value.changed is True
    assert changed.value.escalated is False
    assert changed.value.summary == "trivial"
    assert len(llm.calls) == 1
    assert llm.calls[0]["model"] == "light"
    assert llm.calls[0]["response_format"] is HEARTBEAT_RESPONSE_FORMAT
    assert not await _has_event(bus)


@pytest.mark.anyio
async def test_heartbeat_classifier_escalates_important_change(
    bus: EventBus,
) -> None:
    llm = ScriptedLLM(
        [_classification({"should_notify": True, "summary": "important"})]
    )
    monitor = HeartbeatMonitor(bus, ScriptedProbe(["a", "b"]), llm_client=llm)

    await monitor.check()
    changed = await monitor.check()

    assert isinstance(changed, Ok)
    assert changed.value.escalated is True
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, HeartbeatEvent)
    assert event.summary == "important"
    assert "+b" in event.diff


@pytest.mark.anyio
async def test_heartbeat_invalid_classifier_json_returns_err(bus: EventBus) -> None:
    llm = ScriptedLLM([Ok(LLMResponse(content="not json", tool_calls=()))])
    monitor = HeartbeatMonitor(bus, ScriptedProbe(["a", "b"]), llm_client=llm)

    await monitor.check()
    changed = await monitor.check()

    assert isinstance(changed, Err)
    assert changed.error.code == "heartbeat_classifier_failed"
    assert not await _has_event(bus)


@pytest.mark.anyio
async def test_heartbeat_without_classifier_notifies_on_change(bus: EventBus) -> None:
    monitor = HeartbeatMonitor(bus, ScriptedProbe(["initial"]), baseline_silent=False)

    changed = await monitor.check()

    assert isinstance(changed, Ok)
    assert changed.value.escalated is True
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, HeartbeatEvent)
    assert event.diff


@pytest.mark.anyio
async def test_heartbeat_retries_change_after_classifier_failure(
    bus: EventBus,
) -> None:
    llm = ScriptedLLM(
        [
            Err(AppError("llm_unavailable", "temporary")),
            _classification({"should_notify": True, "summary": "important"}),
        ]
    )
    monitor = HeartbeatMonitor(bus, ScriptedProbe(["a", "b"]), llm_client=llm)

    await monitor.check()
    failed = await monitor.check()
    retried = await monitor.check()

    assert isinstance(failed, Err)
    assert failed.error.code == "heartbeat_classifier_failed"
    assert isinstance(retried, Ok)
    assert retried.value.escalated is True
    assert len(llm.calls) == 2
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, HeartbeatEvent)
    assert "+b" in event.diff


@pytest.mark.anyio
async def test_heartbeat_retries_change_after_publish_failure(
    bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_publish = bus.publish
    calls = 0

    async def flaky_publish(event: Event) -> Result[None, AppError]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return Err(AppError("bus_unavailable", "temporary"))
        return await real_publish(event)

    monkeypatch.setattr(bus, "publish", flaky_publish)
    monitor = HeartbeatMonitor(bus, ScriptedProbe(["a", "b"]))

    await monitor.check()
    failed = await monitor.check()
    retried = await monitor.check()

    assert isinstance(failed, Err)
    assert failed.error.code == "bus_unavailable"
    assert isinstance(retried, Ok)
    assert retried.value.escalated is True
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, HeartbeatEvent)
    assert "+b" in event.diff
