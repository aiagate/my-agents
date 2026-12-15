"""Only live runs need checkpoints. Nested tools share their owning run's state."""

import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    owner TEXT PRIMARY KEY, state TEXT NOT NULL
);
"""

RESUME = (
    "The process restarted. Continue only unfinished work from saved progress. "
    "Interrupted calls may already have taken effect. Never replay them blindly. "
    "Before repeating a send, purchase or other side effect, verify the outcome from authoritative "
    "records using read-only checks. If still unknown, explain the uncertainty and request explicit "
    "user confirmation before retrying, even if originally authorized. Never retry a denial. "
    "Continue routine steps autonomously. A restart grants no approval."
)


class Checkpoint:
    def __init__(self, conn: sqlite3.Connection, owner: str):
        self.conn, self.owner = conn, owner
        row = conn.execute("SELECT state FROM checkpoints WHERE owner=?", (owner,)).fetchone()
        self.data: dict[str, Any] = json.loads(row[0]) if row else {}

    def save(self, **changes: Any) -> None:
        self.data.update(changes)
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?)", (self.owner, json.dumps(self.data)))

    def instructions(self) -> str:
        if self.data.get("decision") and not self.data.get("denied"):
            return RESUME + " The user approved only the specific action described in the last resolved approval."
        return RESUME

    def clear(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM checkpoints WHERE owner=?", (self.owner,))

    @contextmanager
    def activate(self):
        token = current.set(self)
        try:
            yield
        finally:
            current.reset(token)


current: ContextVar[Checkpoint | None] = ContextVar("checkpoint", default=None)
