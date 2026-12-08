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
    JobRecord,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
    deserialize_event,
    serialize_event,
)
from my_agents.result import Err, Ok

SAMPLE_EVENTS: list[Event] = [
    UserMessageEvent(text="hello"),
    WorkerCompletedEvent(
        task_id="task-1",
        kind="bash",
        status="completed",
        summary="done",
        inbox_path="00_inbox/result.md",
    ),
    McpNotificationEvent(
        source="calendar",
        event_name="event_created",
        summary="new event",
        payload={"id": "abc", "nested": {"ok": True}},
    ),
    ScheduledTaskEvent(job_id="job-1", prompt="daily report", payload={"hour": 3}),
    HeartbeatEvent(summary="no changes", diff=""),
    ApprovalRequestEvent(
        request_id="req-1",
        task_id="task-1",
        action_summary="run rm",
        reason="destructive",
    ),
    ApprovalResponseEvent(request_id="req-1", approved=False),
]

INVALID_EVENTS = [
    "not json",
    "[]",
    "{}",
    json.dumps({"event_type": "unknown"}),
    json.dumps({"event_type": 1, "text": "hi"}),
    json.dumps({"event_type": "user_message"}),
    json.dumps({"event_type": "user_message", "text": 1}),
    json.dumps({"event_type": "user_message", "text": True}),
    json.dumps({"event_type": "user_message", "text": "hi", "created_at": 1}),
    json.dumps({"event_type": "user_message", "text": "hi", "extra": "x"}),
    json.dumps(
        {
            "event_type": "mcp_notification",
            "source": "s",
            "event_name": "e",
            "summary": "x",
            "payload": [],
        }
    ),
    json.dumps({"event_type": "approval_response", "request_id": "r", "approved": 1}),
    json.dumps(
        {"event_type": "approval_response", "request_id": "r", "approved": "true"}
    ),
]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "bus.db"


@pytest.fixture
async def bus(db_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(db_path)
    result = await instance.start()
    assert isinstance(result, Ok)
    yield instance
    await instance.close()


@pytest.mark.parametrize("event", SAMPLE_EVENTS)
def test_serialize_deserialize_roundtrip(event: Event) -> None:
    serialized = serialize_event(event)

    assert isinstance(serialized, Ok)
    payload = json.loads(serialized.value)
    assert payload["event_type"] == event.event_type

    deserialized = deserialize_event(serialized.value)

    assert isinstance(deserialized, Ok)
    assert deserialized.value == event


def test_deserialize_fills_defaults_for_common_fields() -> None:
    result = deserialize_event(json.dumps({"event_type": "user_message", "text": "hi"}))

    assert isinstance(result, Ok)
    assert result.value.event_id
    assert result.value.created_at


def test_serialize_rejects_non_json_payload() -> None:
    event = McpNotificationEvent(
        source="s", event_name="e", summary="x", payload={"bad": {1, 2}}
    )

    result = serialize_event(event)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_event"


@pytest.mark.parametrize("raw", INVALID_EVENTS)
def test_deserialize_rejects_invalid_events(raw: str) -> None:
    result = deserialize_event(raw)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_event"


@pytest.mark.anyio
async def test_publish_next_event_and_mark_processed(
    bus: EventBus, db_path: Path
) -> None:
    event = UserMessageEvent(text="hello")

    published = await bus.publish(event)
    assert isinstance(published, Ok)
    assert event.event_id in bus._enqueued_ids
    assert await bus.next_event() == event

    processed = await bus.mark_processed(event.event_id)
    assert isinstance(processed, Ok)
    assert event.event_id not in bus._enqueued_ids
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM events WHERE event_id = ?", (event.event_id,)
        ).fetchone()
    assert row == ("processed",)

    missing = await bus.mark_processed("unknown")
    assert isinstance(missing, Err)
    assert missing.error.code == "not_found"


@pytest.mark.anyio
async def test_mark_interrupted_persists_and_discards_queue(
    bus: EventBus, db_path: Path
) -> None:
    event = UserMessageEvent(text="hello")
    published = await bus.publish(event)
    assert isinstance(published, Ok)
    assert event.event_id in bus._enqueued_ids

    interrupted = await bus.mark_interrupted(event.event_id)

    assert isinstance(interrupted, Ok)
    assert event.event_id not in bus._enqueued_ids
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status, processed_at FROM events WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()
    assert row is not None
    assert row[0] == "interrupted"
    assert row[1] is not None

    missing = await bus.mark_interrupted("unknown")
    assert isinstance(missing, Err)
    assert missing.error.code == "not_found"


@pytest.mark.anyio
async def test_restart_does_not_replay_interrupted_events(db_path: Path) -> None:
    event = UserMessageEvent(text="interrupted")
    bus = EventBus(db_path)
    result = await bus.start()
    assert isinstance(result, Ok)
    published = await bus.publish(event)
    assert isinstance(published, Ok)
    interrupted = await bus.mark_interrupted(event.event_id)
    assert isinstance(interrupted, Ok)
    await bus.close()

    restored = EventBus(db_path)
    started = await restored.start()
    assert isinstance(started, Ok)
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM events WHERE event_id = ?", (event.event_id,)
        ).fetchone()
    assert row == ("interrupted",)


@pytest.mark.anyio
async def test_restart_does_not_replay_in_progress_events(db_path: Path) -> None:
    event = UserMessageEvent(text="in progress")
    bus = EventBus(db_path)
    result = await bus.start()
    assert isinstance(result, Ok)
    published = await bus.publish(event)
    assert isinstance(published, Ok)
    marked = await bus.mark_in_progress(event.event_id)
    assert isinstance(marked, Ok)
    assert event.event_id in bus._enqueued_ids
    await bus.close()

    restored = EventBus(db_path)
    started = await restored.start()
    assert isinstance(started, Ok)
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM events WHERE event_id = ?", (event.event_id,)
        ).fetchone()
    assert row == ("in_progress",)


@pytest.mark.anyio
async def test_start_replays_pending_events_in_order(db_path: Path) -> None:
    first = UserMessageEvent(text="first")
    processed = UserMessageEvent(text="processed")
    third = UserMessageEvent(text="third")

    bus = EventBus(db_path)
    result = await bus.start()
    assert isinstance(result, Ok)
    for event in (first, processed, third):
        published = await bus.publish(event)
        assert isinstance(published, Ok)
    marked = await bus.mark_processed(processed.event_id)
    assert isinstance(marked, Ok)
    await bus.close()

    restored = EventBus(db_path)
    started = await restored.start()
    assert isinstance(started, Ok)
    try:
        assert await restored.next_event() == first
        assert await restored.next_event() == third
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_repeated_start_does_not_duplicate_queue(bus: EventBus) -> None:
    event = UserMessageEvent(text="hello")
    published = await bus.publish(event)
    assert isinstance(published, Ok)
    started = await bus.start()
    assert isinstance(started, Ok)

    assert await bus.next_event() == event
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(bus.next_event(), 0.05)


@pytest.mark.anyio
async def test_job_lifecycle(bus: EventBus) -> None:
    created = await bus.create_job("job-1", "bash", {"command": "ls"})
    assert isinstance(created, Ok)
    assert created.value.status == "queued"
    assert created.value.payload == {"command": "ls"}

    fetched = await bus.get_job("job-1")
    assert isinstance(fetched, Ok)
    assert fetched.value == created.value

    running = await bus.update_job("job-1", status="running", result_summary="working")
    assert isinstance(running, Ok)
    assert running.value.status == "running"
    assert running.value.result_summary == "working"

    completed = await bus.update_job(
        "job-1",
        status="completed",
        result_summary="done",
        inbox_path="00_inbox/job-1.md",
    )
    assert isinstance(completed, Ok)
    assert completed.value.status == "completed"
    assert completed.value.inbox_path == "00_inbox/job-1.md"

    all_jobs = await bus.list_jobs()
    assert isinstance(all_jobs, Ok)
    assert all_jobs.value == [completed.value]

    completed_jobs = await bus.list_jobs("completed")
    assert isinstance(completed_jobs, Ok)
    assert completed_jobs.value == [completed.value]

    failed_jobs = await bus.list_jobs("failed")
    assert isinstance(failed_jobs, Ok)
    assert failed_jobs.value == []

    missing = await bus.get_job("missing")
    assert isinstance(missing, Err)
    assert missing.error.code == "not_found"

    missing_update = await bus.update_job("missing", status="failed")
    assert isinstance(missing_update, Err)
    assert missing_update.error.code == "not_found"


@pytest.mark.anyio
async def test_jobs_persist_across_restart(db_path: Path) -> None:
    bus = EventBus(db_path)
    result = await bus.start()
    assert isinstance(result, Ok)
    created = await bus.create_job("job-1", "scheduled", {"prompt": "report"})
    assert isinstance(created, Ok)
    updated = await bus.update_job(
        "job-1", status="completed", result_summary="reported"
    )
    assert isinstance(updated, Ok)
    await bus.close()

    restored = EventBus(db_path)
    started = await restored.start()
    assert isinstance(started, Ok)
    try:
        fetched = await restored.get_job("job-1")
        assert isinstance(fetched, Ok)
        assert fetched.value == updated.value
        assert isinstance(fetched.value, JobRecord)
        assert fetched.value.result_summary == "reported"
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_create_job_rejects_non_json_payload(bus: EventBus) -> None:
    result = await bus.create_job("job-1", "bash", {"bad": {1, 2}})

    assert isinstance(result, Err)
    assert result.error.code == "invalid_job"
