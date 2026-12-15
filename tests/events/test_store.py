"""Tests for persisted events and the SQLite-backed event bus."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.events import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    Event,
    EventBus,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
    deserialize_event,
    serialize_event,
)
from my_agents.events.consumer import EventConsumer

EVENTS: list[Event] = [
    UserMessageEvent(text="hello"),
    WorkerCompletedEvent(task_id="t1", kind="bash", status="completed", summary="done", inbox_path="inbox.md"),
    McpNotificationEvent(source="calendar", event_name="created", summary="new", payload={"id": "a"}),
    ScheduledTaskEvent(job_id="j1", prompt="report", payload={"hour": 3}),
    HeartbeatEvent(),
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
def test_deserialize_aliases(raw_type: str, expected: type[Event]) -> None:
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
        assert await asyncio.wait_for(restored.next_event(), 1) == in_progress
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(restored.next_event(), 0.05)
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_stopping_consumer_preserves_inflight_delivery(bus: EventBus, tmp_path: Path) -> None:
    entered = asyncio.Event()

    async def block(event: Event) -> None:
        entered.set()
        await asyncio.Event().wait()

    event = UserMessageEvent(text="waiting")
    consumer = EventConsumer(bus, block)
    await consumer.start()
    try:
        await bus.publish(event)
        await asyncio.wait_for(entered.wait(), 3)
    finally:
        await consumer.stop()

    with sqlite3.connect(tmp_path / "data" / "bus.db") as conn:
        row = conn.execute("SELECT status FROM events WHERE event_id=?", (event.event_id,)).fetchone()
    assert row == ("in_progress",)


@pytest.mark.anyio
async def test_heartbeat_trigger_is_cleaned_only_after_success(bus: EventBus, tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "bus.db"
    processed, failed = HeartbeatEvent(), HeartbeatEvent()

    for event in (processed, failed):
        await bus.publish(event)
    await bus.mark_processed(processed.event_id)
    await bus.mark_in_progress(failed.event_id)
    await bus.mark_failed(failed.event_id)

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT 1 FROM events WHERE event_id=?", (processed.event_id,)).fetchone() is None
        assert conn.execute("SELECT status FROM events WHERE event_id=?", (failed.event_id,)).fetchone() == ("failed",)
