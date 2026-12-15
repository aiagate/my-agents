"""SQLite-backed event queue."""

import asyncio
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from my_agents import recovery
from my_agents.events.models import Event, UserMessageEvent, deserialize_event, serialize_event

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, payload_json TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, processed_at TEXT
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class EventBus:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: asyncio.Queue[Event] = asyncio.Queue()
        self._enqueued_ids: set[str] = set()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA + recovery.SCHEMA)

    async def start(self) -> None:
        with self._lock:
            for event_id, raw, status in self._conn.execute(
                "SELECT event_id, payload_json, status FROM events WHERE status IN ('pending','in_progress') "
                "ORDER BY EXISTS(SELECT 1 FROM checkpoints WHERE owner='turn:' || event_id "
                "AND json_extract(state, '$.offset') IS NOT NULL) DESC, created_at, rowid"
            ):
                if event_id not in self._enqueued_ids:
                    if status == "in_progress":
                        self.checkpoint(event_id).save(resuming=True)
                    self._queue.put_nowait(deserialize_event(raw))
                    self._enqueued_ids.add(event_id)

    def checkpoint(self, turn_id: str) -> recovery.Checkpoint:
        return recovery.Checkpoint(self._conn, "turn:" + turn_id)

    def accept(self, event: UserMessageEvent) -> None:
        # AG-UI owns the live delivery. Only a new process should enqueue it.
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO events VALUES (?, 'direct', ?, 'in_progress', ?, NULL)",
                (event.event_id, serialize_event(event), event.created_at),
            )
            self._enqueued_ids.add(event.event_id)

    async def publish(self, event: Event) -> None:
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO events (event_id, event_type, payload_json, status, created_at)"
                    " VALUES (?, ?, ?, 'pending', ?) ON CONFLICT(event_id) DO NOTHING",
                    (event.event_id, event.event_type, serialize_event(event), event.created_at),
                )
            if not cursor.rowcount:
                return
            self._enqueued_ids.add(event.event_id)
            self._queue.put_nowait(event)

    async def next_event(self) -> Event:
        return await self._queue.get()

    def _mark(self, event_id: str, status: str) -> None:
        finished = status != "in_progress"
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE events SET status=?, processed_at=? WHERE event_id=?",
                (status, _utc_now() if finished else None, event_id),
            )
            if not cursor.rowcount:
                raise KeyError(event_id)
            if finished:
                self._conn.execute("DELETE FROM checkpoints WHERE owner=?", ("turn:" + event_id,))
                self._conn.execute("DELETE FROM events WHERE event_id=? AND event_type='direct'", (event_id,))
                if status == "processed":
                    # Heartbeat triggers are only needed for crash recovery. Keeping every
                    # successful periodic check would grow the event table without retaining
                    # chat history; failures stay recorded for the error notification path.
                    self._conn.execute(
                        "DELETE FROM events WHERE event_id=? AND event_type IN ('heartbeat','heartbeat_alert')",
                        (event_id,),
                    )
                self._enqueued_ids.discard(event_id)

    async def mark_in_progress(self, event_id: str) -> None:
        self._mark(event_id, "in_progress")

    async def mark_processed(self, event_id: str) -> None:
        self._mark(event_id, "processed")

    async def mark_interrupted(self, event_id: str) -> None:
        self._mark(event_id, "interrupted")

    async def mark_failed(self, event_id: str) -> None:
        self._mark(event_id, "failed")

    async def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._queue.shutdown(immediate=True)
