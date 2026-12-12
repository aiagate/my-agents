"""SQLite-backed event queue and job store."""

import asyncio
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from my_agents.bus.events import Event, deserialize_event, serialize_event

type JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, payload_json TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, processed_at TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
    payload_json TEXT NOT NULL, result_summary TEXT NOT NULL, inbox_path TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""
_JOB_COLUMNS = "job_id, kind, status, payload_json, result_summary, inbox_path, created_at, updated_at"
_ORPHANED_SUMMARY = "interrupted: the process restarted before this job finished"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class JobRecord:
    job_id: str
    kind: str
    status: JobStatus
    payload: dict[str, Any]
    result_summary: str
    inbox_path: str
    created_at: str
    updated_at: str


def _job(row: tuple) -> JobRecord:
    job_id, kind, status, raw, summary, inbox, created, updated = row
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("stored job payload is not an object")
    return JobRecord(job_id, kind, status, payload, summary, inbox, created, updated)


class EventBus:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: asyncio.Queue[Event] = asyncio.Queue()
        self._enqueued_ids: set[str] = set()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        # Jobs this instance is running right now, so a repeated start() leaves them alone.
        self._running_jobs: set[str] = set()

    async def start(self) -> None:
        with self._lock:
            for event_id, raw in self._conn.execute(
                "SELECT event_id, payload_json FROM events WHERE status='pending' ORDER BY created_at, rowid"
            ):
                if event_id not in self._enqueued_ids:
                    self._queue.put_nowait(deserialize_event(raw))
                    self._enqueued_ids.add(event_id)
            self._fail_orphaned_jobs()

    def _fail_orphaned_jobs(self) -> None:
        """Record jobs left 'running' by a dead process as interrupted.

        Their worker task died with the process, so they are never resumed; the job
        keeps the failure instead of looking busy forever. Jobs this instance running
        (a second start() in the same process) are not touched.
        """
        with self._conn:
            for (job_id,) in self._conn.execute("SELECT job_id FROM jobs WHERE status='running'"):
                if job_id in self._running_jobs:
                    continue
                self._conn.execute(
                    "UPDATE jobs SET status='failed', result_summary=?, updated_at=? WHERE job_id=?",
                    (_ORPHANED_SUMMARY, _utc_now(), job_id),
                )

    async def publish(self, event: Event) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO events (event_id, event_type, payload_json, status, created_at)"
                    " VALUES (?, ?, ?, 'pending', ?)",
                    (event.event_id, event.event_type, serialize_event(event), event.created_at),
                )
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
                self._enqueued_ids.discard(event_id)

    async def mark_in_progress(self, event_id: str) -> None:
        self._mark(event_id, "in_progress")

    async def mark_processed(self, event_id: str) -> None:
        self._mark(event_id, "processed")

    async def mark_interrupted(self, event_id: str) -> None:
        self._mark(event_id, "interrupted")

    async def mark_failed(self, event_id: str) -> None:
        self._mark(event_id, "failed")

    async def create_job(
        self, job_id: str, kind: str, payload: dict[str, Any] | None = None, status: JobStatus = "queued"
    ) -> JobRecord:
        now = _utc_now()
        payload = {} if payload is None else payload
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO jobs ({_JOB_COLUMNS}) VALUES (?, ?, ?, ?, '', '', ?, ?)",
                (job_id, kind, status, json.dumps(payload, ensure_ascii=False), now, now),
            )
            self._track_running(job_id, status)
        return JobRecord(job_id, kind, status, payload, "", "", now, now)

    def _get_job(self, job_id: str) -> JobRecord:
        row = self._conn.execute(f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _job(row)

    def _track_running(self, job_id: str, status: str) -> None:
        if status == "running":
            self._running_jobs.add(job_id)
        else:
            self._running_jobs.discard(job_id)

    async def update_job(
        self, job_id: str, *, status: JobStatus, result_summary: str = "", inbox_path: str = ""
    ) -> JobRecord:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET status=?, result_summary=?, inbox_path=?, updated_at=? WHERE job_id=?",
                (status, result_summary, inbox_path, _utc_now(), job_id),
            )
            self._track_running(job_id, status)
            return self._get_job(job_id)

    async def get_job(self, job_id: str) -> JobRecord:
        with self._lock:
            return self._get_job(job_id)

    async def list_jobs(self, status: str | None = None) -> list[JobRecord]:
        query = f"SELECT {_JOB_COLUMNS} FROM jobs"
        params = () if status is None else (status,)
        if params:
            query += " WHERE status=?"
        with self._lock:
            return [_job(row) for row in self._conn.execute(query + " ORDER BY created_at, rowid", params)]

    async def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._queue.shutdown(immediate=True)
