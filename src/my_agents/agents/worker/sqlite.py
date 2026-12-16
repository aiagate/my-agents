"""Durable jobs, independent of event delivery, in the existing application database."""

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from my_agents import recovery
from my_agents.events.models import WorkerCompletedEvent

from .jobs import JobRecord, JobStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
    payload_json TEXT NOT NULL, result_summary TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""
_JOB_COLUMNS = "job_id, kind, status, payload_json, result_summary, created_at, updated_at"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _job(row: tuple) -> JobRecord:
    job_id, kind, status, raw, summary, created, updated = row
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("stored job payload is not an object")
    return JobRecord(job_id, kind, status, payload, summary, created, updated)


class SQLiteJobStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA + recovery.SCHEMA)

    def checkpoint(self, job_id: str) -> recovery.Checkpoint:
        return recovery.Checkpoint(self._conn, "job:" + job_id)

    def unpublished(self) -> list[WorkerCompletedEvent]:
        rows = self._conn.execute(
            "SELECT json_extract(state, '$.completion') FROM checkpoints "
            "WHERE owner LIKE 'job:%' AND json_extract(state, '$.completion') IS NOT NULL"
        )
        return [WorkerCompletedEvent.model_validate_json(raw) for (raw,) in rows]

    async def create_job(
        self, job_id: str, kind: str, payload: dict[str, Any] | None = None, status: JobStatus = "queued"
    ) -> JobRecord:
        now = _utc_now()
        payload = {} if payload is None else payload
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO jobs ({_JOB_COLUMNS}) VALUES (?, ?, ?, ?, '', ?, ?)",
                (job_id, kind, status, json.dumps(payload, ensure_ascii=False), now, now),
            )
        return JobRecord(job_id, kind, status, payload, "", now, now)

    def _get_job(self, job_id: str) -> JobRecord:
        row = self._conn.execute(f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _job(row)

    async def update_job(self, job_id: str, *, status: JobStatus, result_summary: str = "") -> JobRecord:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET status=?, result_summary=?, updated_at=? WHERE job_id=?",
                (status, result_summary, _utc_now(), job_id),
            )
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
