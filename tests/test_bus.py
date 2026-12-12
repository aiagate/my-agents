"""Tests for persisted events and the SQLite-backed event bus."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.bus import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    Event,
    EventBus,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    VoiceUtteranceEvent,
    WorkerCompletedEvent,
    deserialize_event,
    serialize_event,
)

EVENTS: list[Event] = [
    UserMessageEvent(text="hello"),
    VoiceUtteranceEvent(text="spoken"),
    WorkerCompletedEvent(task_id="t1", kind="bash", status="completed", summary="done", inbox_path="inbox.md"),
    McpNotificationEvent(source="calendar", event_name="created", summary="new", payload={"id": "a"}),
    ScheduledTaskEvent(job_id="j1", prompt="report", payload={"hour": 3}),
    HeartbeatEvent(summary="no changes", diff=""),
    ApprovalRequestEvent(request_id="r1", task_id="t1", action_summary="rm", reason="destructive"),
    ApprovalResponseEvent(request_id="r1", approved=False),
]


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "data" / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


@pytest.mark.parametrize("event", EVENTS)
def test_roundtrip(event: Event) -> None:
    payload = json.loads(serialize_event(event))

    assert payload["event_type"] == event.event_type
    assert deserialize_event(serialize_event(event)) == event


def test_deserialize_fills_defaults_and_allows_unknown_fields() -> None:
    raw = json.dumps({"event_type": "user_message", "text": "hi", "extra": {"nested": True}})

    event = deserialize_event(raw)

    assert isinstance(event, UserMessageEvent)
    assert event.text == "hi"
    assert event.event_id
    assert event.created_at
    assert event.model_extra == {"extra": {"nested": True}}


@pytest.mark.parametrize(
    ("raw_type", "expected"),
    [
        ("mcp_event", McpNotificationEvent),
        ("scheduled_trigger", ScheduledTaskEvent),
        ("heartbeat_alert", HeartbeatEvent),
        ("cua_approval_request", ApprovalRequestEvent),
        ("cua_approval_response", ApprovalResponseEvent),
    ],
)
def test_deserialize_aliases(raw_type: str, expected: type) -> None:
    payload = {
        "event_type": raw_type,
        "source": "s",
        "event_name": "e",
        "summary": "x",
        "job_id": "j",
        "prompt": "p",
        "request_id": "r",
        "task_id": "t",
        "action_summary": "a",
        "approved": True,
    }

    fields = expected.model_fields
    event = deserialize_event(json.dumps({key: value for key, value in payload.items() if key in fields}))

    assert isinstance(event, expected)
    assert event.event_type == raw_type


def _status(db_path: Path, event_id: str) -> tuple[str, str | None]:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status, processed_at FROM events WHERE event_id=?", (event_id,)).fetchone()
    return row


@pytest.mark.anyio
async def test_publish_and_mark_states(bus: EventBus, tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "bus.db"
    event = UserMessageEvent(text="hello")

    await bus.publish(event)
    assert await bus.next_event() == event

    await bus.mark_in_progress(event.event_id)
    assert _status(db_path, event.event_id) == ("in_progress", None)
    await bus.mark_interrupted(event.event_id)
    assert _status(db_path, event.event_id)[0] == "interrupted"
    assert _status(db_path, event.event_id)[1] is not None
    await bus.mark_failed(event.event_id)
    assert _status(db_path, event.event_id)[0] == "failed"
    await bus.mark_processed(event.event_id)
    assert _status(db_path, event.event_id)[0] == "processed"


@pytest.mark.anyio
async def test_unknown_event_id_raises_key_error(bus: EventBus) -> None:
    for mark in (bus.mark_in_progress, bus.mark_processed, bus.mark_interrupted, bus.mark_failed):
        with pytest.raises(KeyError):
            await mark("missing")


@pytest.mark.anyio
async def test_pending_events_are_redelivered_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "bus.db"
    first, processed, third = (
        UserMessageEvent(text="first"),
        UserMessageEvent(text="processed"),
        UserMessageEvent(text="third"),
    )

    bus = EventBus(db_path)
    await bus.start()
    for event in (first, processed, third):
        await bus.publish(event)
    await bus.mark_processed(processed.event_id)
    await bus.close()

    restored = EventBus(db_path)
    await restored.start()
    try:
        assert await restored.next_event() == first
        assert await restored.next_event() == third
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_finished_events_are_not_redelivered_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "bus.db"
    interrupted, failed, in_progress = (
        UserMessageEvent(text="interrupted"),
        UserMessageEvent(text="failed"),
        UserMessageEvent(text="in progress"),
    )

    bus = EventBus(db_path)
    await bus.start()
    for event in (interrupted, failed, in_progress):
        await bus.publish(event)
    await bus.mark_interrupted(interrupted.event_id)
    await bus.mark_failed(failed.event_id)
    await bus.mark_in_progress(in_progress.event_id)
    await bus.close()

    restored = EventBus(db_path)
    await restored.start()
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_orphaned_running_job_is_recorded_as_failed_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "bus.db"
    bus = EventBus(db_path)
    await bus.start()
    await bus.create_job("job-1", "bash", {"prompt": "slow"})
    await bus.update_job("job-1", status="running")
    await bus.close()

    restored = EventBus(db_path)
    await restored.start()
    try:
        orphaned = await restored.get_job("job-1")
        assert orphaned.status == "failed"
        assert orphaned.result_summary.startswith("interrupted:")
        assert await restored.list_jobs("running") == []

        # Never re-run: a further restart keeps the recorded failure.
        await restored.start()
        assert (await restored.get_job("job-1")).status == "failed"
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_restart_keeps_jobs_this_bus_is_running(tmp_path: Path) -> None:
    bus = EventBus(tmp_path / "bus.db")
    await bus.start()
    try:
        await bus.create_job("live", "bash")
        await bus.update_job("live", status="running")
        await bus.create_job("live-at-create", "bash", status="running")

        await bus.start()  # same instance: these jobs are genuinely in flight

        assert (await bus.get_job("live")).status == "running"
        assert (await bus.get_job("live-at-create")).status == "running"

        await bus.update_job("live", status="completed", result_summary="done")
        await bus.start()
        assert (await bus.get_job("live")).status == "completed"
    finally:
        await bus.close()


@pytest.mark.anyio
async def test_job_lifecycle(bus: EventBus) -> None:
    created = await bus.create_job("job-1", "bash", {"command": "ls"})
    assert (created.status, created.payload) == ("queued", {"command": "ls"})
    assert await bus.get_job("job-1") == created

    running = await bus.update_job("job-1", status="running", result_summary="working")
    assert (running.status, running.result_summary) == ("running", "working")

    completed = await bus.update_job(
        "job-1", status="completed", result_summary="done", inbox_path="00_inbox/job-1.md"
    )
    assert (completed.status, completed.inbox_path) == ("completed", "00_inbox/job-1.md")
    assert await bus.list_jobs() == [completed]
    assert await bus.list_jobs("completed") == [completed]
    assert await bus.list_jobs("failed") == []

    with pytest.raises(KeyError):
        await bus.get_job("missing")
    with pytest.raises(KeyError):
        await bus.update_job("missing", status="failed")
