"""SQLite-backed event queue and job store."""

import asyncio
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from my_agents.bus.events import Event, deserialize_event, serialize_event
from my_agents.result import AppError, Err, Ok, Result

type JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    processed_at TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    result_summary TEXT NOT NULL,
    inbox_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_JOB_COLUMNS = (
    "job_id, kind, status, payload_json, result_summary, inbox_path, "
    "created_at, updated_at"
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _db_error(message: str, exc: sqlite3.Error) -> AppError:
    return AppError("db_error", message, str(exc))


def _closed_error() -> AppError:
    return AppError("bus_closed", "event bus is closed")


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


def _job_from_row(row: sqlite3.Row) -> Result[JobRecord, AppError]:
    job_id, kind, status, payload_json, summary, inbox, created, updated = row
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError) as exc:
        return Err(AppError("invalid_job", "stored payload is malformed", str(exc)))
    if not isinstance(payload, dict):
        return Err(AppError("invalid_job", "stored payload is not an object"))
    return Ok(
        JobRecord(
            job_id=job_id,
            kind=kind,
            status=cast(JobStatus, status),
            payload=payload,
            result_summary=summary,
            inbox_path=inbox,
            created_at=created,
            updated_at=updated,
        )
    )


class EventBus:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: asyncio.Queue[Event] = asyncio.Queue()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._closed = False
        # Guards against replaying events that are already on the queue.
        self._enqueued_ids: set[str] = set()
        with self._lock:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._conn:
            self._conn.executescript(_SCHEMA)

    async def start(self) -> Result[None, AppError]:
        if self._closed:
            return Err(_closed_error())
        with self._lock:
            try:
                self._ensure_schema()
                rows = self._conn.execute(
                    "SELECT event_id, payload_json FROM events"
                    " WHERE status = 'pending' ORDER BY created_at, rowid"
                ).fetchall()
            except sqlite3.Error as exc:
                return Err(_db_error("failed to load pending events", exc))
        for event_id, payload_json in rows:
            if event_id in self._enqueued_ids:
                continue
            result = deserialize_event(payload_json)
            if isinstance(result, Err):
                return Err(result.error)
            self._enqueued_ids.add(event_id)
            await self._queue.put(result.value)
        return Ok(None)

    async def publish(self, event: Event) -> Result[None, AppError]:
        if self._closed:
            return Err(_closed_error())
        serialized = serialize_event(event)
        if isinstance(serialized, Err):
            return Err(serialized.error)
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO events"
                        " (event_id, event_type, payload_json, status, created_at)"
                        " VALUES (?, ?, ?, 'pending', ?)",
                        (
                            event.event_id,
                            event.event_type,
                            serialized.value,
                            event.created_at,
                        ),
                    )
            except sqlite3.Error as exc:
                return Err(_db_error("failed to persist event", exc))
        self._enqueued_ids.add(event.event_id)
        await self._queue.put(event)
        return Ok(None)

    async def next_event(self) -> Event:
        return await self._queue.get()

    async def mark_in_progress(self, event_id: str) -> Result[None, AppError]:
        if self._closed:
            return Err(_closed_error())
        with self._lock:
            try:
                with self._conn:
                    cursor = self._conn.execute(
                        "UPDATE events SET status = 'in_progress' WHERE event_id = ?",
                        (event_id,),
                    )
                    if cursor.rowcount == 0:
                        return Err(
                            AppError("not_found", f"event not found: {event_id}")
                        )
            except sqlite3.Error as exc:
                return Err(_db_error("failed to mark event in progress", exc))
        return Ok(None)

    async def mark_processed(self, event_id: str) -> Result[None, AppError]:
        if self._closed:
            return Err(_closed_error())
        with self._lock:
            try:
                with self._conn:
                    cursor = self._conn.execute(
                        "UPDATE events SET status = 'processed', processed_at = ?"
                        " WHERE event_id = ?",
                        (_utc_now(), event_id),
                    )
                    if cursor.rowcount == 0:
                        return Err(
                            AppError("not_found", f"event not found: {event_id}")
                        )
            except sqlite3.Error as exc:
                return Err(_db_error("failed to mark event processed", exc))
        self._enqueued_ids.discard(event_id)
        return Ok(None)

    async def mark_interrupted(self, event_id: str) -> Result[None, AppError]:
        if self._closed:
            return Err(_closed_error())
        with self._lock:
            try:
                with self._conn:
                    cursor = self._conn.execute(
                        "UPDATE events SET status = 'interrupted', processed_at = ?"
                        " WHERE event_id = ?",
                        (_utc_now(), event_id),
                    )
                    if cursor.rowcount == 0:
                        return Err(
                            AppError("not_found", f"event not found: {event_id}")
                        )
            except sqlite3.Error as exc:
                return Err(_db_error("failed to mark event interrupted", exc))
        self._enqueued_ids.discard(event_id)
        return Ok(None)

    async def create_job(
        self,
        job_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        status: JobStatus = "queued",
    ) -> Result[JobRecord, AppError]:
        if self._closed:
            return Err(_closed_error())
        now = _utc_now()
        job_payload = {} if payload is None else payload
        try:
            payload_json = json.dumps(job_payload, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            return Err(AppError("invalid_job", "payload is not serializable", str(exc)))
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        f"INSERT INTO jobs ({_JOB_COLUMNS})"
                        " VALUES (?, ?, ?, ?, '', '', ?, ?)",
                        (job_id, kind, status, payload_json, now, now),
                    )
            except sqlite3.Error as exc:
                return Err(_db_error("failed to create job", exc))
        return Ok(
            JobRecord(
                job_id=job_id,
                kind=kind,
                status=status,
                payload=job_payload,
                result_summary="",
                inbox_path="",
                created_at=now,
                updated_at=now,
            )
        )

    async def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        result_summary: str = "",
        inbox_path: str = "",
    ) -> Result[JobRecord, AppError]:
        if self._closed:
            return Err(_closed_error())
        now = _utc_now()
        with self._lock:
            try:
                with self._conn:
                    cursor = self._conn.execute(
                        "UPDATE jobs SET status = ?, result_summary = ?,"
                        " inbox_path = ?, updated_at = ? WHERE job_id = ?",
                        (status, result_summary, inbox_path, now, job_id),
                    )
                    if cursor.rowcount == 0:
                        return Err(AppError("not_found", f"job not found: {job_id}"))
                    row = self._conn.execute(
                        f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id = ?", (job_id,)
                    ).fetchone()
            except sqlite3.Error as exc:
                return Err(_db_error("failed to update job", exc))
        if row is None:  # pragma: no cover - rowcount already checked
            return Err(AppError("not_found", f"job not found: {job_id}"))
        return _job_from_row(row)

    async def get_job(self, job_id: str) -> Result[JobRecord, AppError]:
        if self._closed:
            return Err(_closed_error())
        with self._lock:
            try:
                row = self._conn.execute(
                    f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
            except sqlite3.Error as exc:
                return Err(_db_error("failed to read job", exc))
        if row is None:
            return Err(AppError("not_found", f"job not found: {job_id}"))
        return _job_from_row(row)

    async def list_jobs(
        self, status: str | None = None
    ) -> Result[list[JobRecord], AppError]:
        if self._closed:
            return Err(_closed_error())
        query = f"SELECT {_JOB_COLUMNS} FROM jobs"
        params: tuple[str, ...] = ()
        if status is not None:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at, rowid"
        with self._lock:
            try:
                rows = self._conn.execute(query, params).fetchall()
            except sqlite3.Error as exc:
                return Err(_db_error("failed to list jobs", exc))
        jobs: list[JobRecord] = []
        for row in rows:
            result = _job_from_row(row)
            if isinstance(result, Err):
                return Err(result.error)
            jobs.append(result.value)
        return Ok(jobs)

    async def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
