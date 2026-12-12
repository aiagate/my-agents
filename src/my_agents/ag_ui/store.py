"""SQLite-backed per-thread Pydantic AI message history store for AG-UI."""

import asyncio
import sqlite3
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ag_ui_threads (
    thread_id TEXT PRIMARY KEY,
    messages_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class AgUIThreadStore:
    """Persist full Pydantic AI message histories keyed by AG-UI ``thread_id``."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._thread_locks: dict[str, asyncio.Lock] = {}
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)

    def lock_for(self, thread_id: str) -> asyncio.Lock:
        """Return the per-thread lock serializing load -> run -> save turns."""
        lock = self._thread_locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._thread_locks[thread_id] = lock
        return lock

    def load(self, thread_id: str) -> list[ModelMessage]:
        """Load stored Pydantic AI messages for ``thread_id``, or ``[]`` if unseen."""
        with self._db_lock:
            row = self._conn.execute(
                "SELECT messages_json FROM ag_ui_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return []
        return list(ModelMessagesTypeAdapter.validate_json(row[0]))

    def save(self, thread_id: str, messages: Sequence[ModelMessage]) -> None:
        """Persist the full Pydantic AI message list for ``thread_id``."""
        payload = ModelMessagesTypeAdapter.dump_json(list(messages)).decode("utf-8")
        now = _utc_now()
        with self._db_lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO ag_ui_threads (thread_id, messages_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (thread_id, payload, now),
            )

    def delete(self, thread_id: str) -> bool:
        """Delete a thread's stored history and drop its lock when idle."""
        lock = self._thread_locks.get(thread_id)
        if lock is not None and not lock.locked():
            self._thread_locks.pop(thread_id, None)
        with self._db_lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM ag_ui_threads WHERE thread_id = ?",
                (thread_id,),
            )
            return cursor.rowcount > 0

    def list_threads(self) -> list[dict[str, str]]:
        """List stored thread IDs ordered by most recently updated."""
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT thread_id, updated_at FROM ag_ui_threads ORDER BY updated_at DESC"
            ).fetchall()
        return [{"thread_id": row[0], "updated_at": row[1]} for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._db_lock:
            self._conn.close()
