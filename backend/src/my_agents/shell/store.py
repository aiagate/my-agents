import json
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import assert_never
from uuid import uuid7

from flow_res import Err, Ok, Result

from my_agents.core.types import (
    DEFAULT_CONVERSATION_ID,
    DEFAULT_TIMELINE_LIMIT,
    AppError,
    AppErrorKind,
    MessageOrigin,
    Record,
    RecordKind,
    SecretStr,
    TimelineItem,
    TimelineKind,
)
from my_agents.shell.push import PushSubscription

CURRENT_SCHEMA_VERSION = 11


@dataclass(frozen=True, slots=True)
class RecordedWakeup:
    record: Record
    has_reflections: bool


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE records (
        record_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        occurred_at TEXT NOT NULL,
        received_at TEXT NOT NULL,
        source TEXT NOT NULL,
        name TEXT NOT NULL,
        content TEXT NOT NULL,
        data_json TEXT NOT NULL,
        related_id TEXT,
        external_id TEXT,
        UNIQUE(source, external_id)
    )
    """,
    """
    CREATE TABLE reflections (
        reflection_id TEXT PRIMARY KEY,
        due_at TEXT NOT NULL,
        topic TEXT NOT NULL,
        wakeup_id TEXT REFERENCES records(record_id)
    )
    """,
    "CREATE INDEX reflections_due ON reflections(due_at, reflection_id)",
    """
    CREATE TABLE push_subscriptions (
        endpoint TEXT PRIMARY KEY,
        p256dh TEXT NOT NULL,
        auth TEXT NOT NULL,
        conversation_id TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE mcp_event_cursors (
        subscription_key TEXT PRIMARY KEY,
        cursor TEXT NOT NULL
    )
    """,
)


def _stamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _storage(message: str) -> AppError:
    return AppError(AppErrorKind.STORAGE, message)


def _record(row: sqlite3.Row) -> Record:
    return Record(
        row["record_id"],
        RecordKind(row["kind"]),
        datetime.fromisoformat(row["occurred_at"]),
        datetime.fromisoformat(row["received_at"]),
        row["source"],
        row["name"],
        row["content"],
        row["data_json"],
        row["related_id"],
        row["external_id"],
    )


def _push_subscription(row: sqlite3.Row) -> PushSubscription:
    return PushSubscription(
        row["endpoint"],
        row["p256dh"],
        SecretStr(row["auth"]),
        datetime.fromisoformat(row["created_at"]),
        row["conversation_id"],
    )


def timeline_item(record: Record) -> TimelineItem | None:
    origin = None
    match record.kind:
        case RecordKind.USER:
            kind = TimelineKind.TURN
            origin = MessageOrigin.USER
        case RecordKind.ASSISTANT:
            kind = TimelineKind.TURN
            origin = (
                MessageOrigin.REPLY
                if record.name == "reply"
                else MessageOrigin.PROACTIVE
            )
        case RecordKind.REACTION:
            kind = TimelineKind.REACTION
        case RecordKind.ERROR:
            kind = TimelineKind.ERROR
        case (
            RecordKind.OBSERVATION
            | RecordKind.HEARTBEAT
            | RecordKind.REFLECTION
            | RecordKind.TOOL_RESULT
        ):
            return None
        case _:
            assert_never(record.kind)
    return TimelineItem(
        kind,
        DEFAULT_CONVERSATION_ID,
        record.content,
        record.received_at,
        record.record_id,
        record.related_id,
        origin,
    )


def _check_version(version: int, tables: int) -> None:
    if version == CURRENT_SCHEMA_VERSION:
        return
    if version == 0 and tables == 0:
        return
    raise ValueError(
        f"Incompatible database schema version {version} (expected "
        f"{CURRENT_SCHEMA_VERSION}). Remove the old database or choose a fresh DATA_DIR."
    )


def _require_supported_version(connection: sqlite3.Connection) -> int:
    # One statement keeps user_version and sqlite_master in one snapshot: a
    # concurrent first-time commit must not look like v0 with tables present.
    row = connection.execute(
        "SELECT (SELECT user_version FROM pragma_user_version), "
        "(SELECT COUNT(*) FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%')"
    ).fetchone()
    version = int(row[0])
    _check_version(version, int(row[1]))
    return version


class Store:
    def __init__(
        self,
        db_path: Path,
        *,
        schema_statements: Sequence[str] = _SCHEMA_STATEMENTS,
    ) -> None:
        self._db = db_path
        self._schema_statements = tuple(schema_statements)
        self._init_error: AppError | None = None
        self._initialized: bool = False
        if db_path.exists():
            self._init_error = self._prepare()

    def _prepare(self) -> AppError | None:
        checked = self._read(lambda _connection: None, empty=None)
        return checked.error if isinstance(checked, Err) else None

    def _open(self, *, readonly: bool) -> sqlite3.Connection:
        if readonly:
            connection = sqlite3.connect(
                f"{self._db.absolute().as_uri()}?mode=ro", uri=True
            )
        else:
            self._db.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self._db)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            if not readonly and not self._initialized:
                self._initialize(connection)
        except BaseException:
            connection.close()
            raise
        return connection

    def _initialize(self, connection: sqlite3.Connection) -> None:
        created = False
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = connection.execute(
                "SELECT (SELECT user_version FROM pragma_user_version), "
                "(SELECT COUNT(*) FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%')"
            ).fetchone()
            version = int(row[0])
            _check_version(version, int(row[1]))
            created = version != CURRENT_SCHEMA_VERSION
            if created:
                for statement in self._schema_statements:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            with suppress(sqlite3.Error):
                connection.execute("ROLLBACK")
            raise
        # SQLite forbids switching journal_mode inside an open transaction, and WAL persists in the DB header.
        if created:
            with suppress(sqlite3.OperationalError):
                connection.execute("PRAGMA journal_mode = WAL")
        self._initialized = True

    def _read[T](
        self, operation: Callable[[sqlite3.Connection], T], *, empty: T
    ) -> Result[T, AppError]:
        if self._init_error is not None:
            return Err(self._init_error)
        if not self._db.exists():
            return Ok(empty)
        try:
            with closing(self._open(readonly=True)) as connection:
                if _require_supported_version(connection) == 0:
                    return Ok(empty)
                return Ok(operation(connection))
        except (sqlite3.Error, OSError, ValueError) as exc:
            return Err(_storage(str(exc)))

    def _write[T](
        self, operation: Callable[[sqlite3.Connection], T]
    ) -> Result[T, AppError]:
        if self._init_error is not None:
            return Err(self._init_error)
        try:
            with closing(self._open(readonly=False)) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                return Ok(operation(connection))
        except (sqlite3.Error, OSError, ValueError) as exc:
            return Err(_storage(str(exc)))

    def append_record(
        self,
        kind: RecordKind,
        *,
        source: str,
        name: str,
        content: str,
        occurred_at: datetime,
        received_at: datetime,
        data_json: str = "{}",
        related_id: str | None = None,
        external_id: str | None = None,
    ) -> Result[tuple[Record, bool], AppError]:
        def run(connection: sqlite3.Connection) -> tuple[Record, bool]:
            record_id = str(uuid7())
            row = connection.execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(source, external_id) DO NOTHING RETURNING *",
                (
                    record_id,
                    kind.value,
                    _stamp(occurred_at),
                    _stamp(received_at),
                    source,
                    name,
                    content,
                    data_json,
                    related_id,
                    external_id,
                ),
            ).fetchone()
            if row is not None:
                return _record(row), False
            existing = connection.execute(
                "SELECT * FROM records WHERE source = ? AND external_id = ?",
                (source, external_id),
            ).fetchone()
            return _record(existing), True

        return self._write(run)

    def mcp_event_cursor(self, subscription_key: str) -> Result[str | None, AppError]:
        def run(connection: sqlite3.Connection) -> str | None:
            row = connection.execute(
                "SELECT cursor FROM mcp_event_cursors WHERE subscription_key = ?",
                (subscription_key,),
            ).fetchone()
            return str(row["cursor"]) if row is not None else None

        return self._read(run, empty=None)

    def save_mcp_event_cursor(
        self, subscription_key: str, cursor: str | None
    ) -> Result[None, AppError]:
        def run(connection: sqlite3.Connection) -> None:
            if cursor is None:
                connection.execute(
                    "DELETE FROM mcp_event_cursors WHERE subscription_key = ?",
                    (subscription_key,),
                )
            else:
                connection.execute(
                    "INSERT INTO mcp_event_cursors VALUES (?, ?) "
                    "ON CONFLICT(subscription_key) DO UPDATE SET cursor = excluded.cursor",
                    (subscription_key, cursor),
                )

        return self._write(run)

    def recent_records(self, *, limit: int) -> Result[tuple[Record, ...], AppError]:
        def run(connection: sqlite3.Connection) -> tuple[Record, ...]:
            rows = connection.execute(
                "SELECT * FROM records WHERE kind <> 'error' "
                "ORDER BY record_id DESC LIMIT ?",
                (limit,),
            )
            return tuple(_record(row) for row in reversed(rows.fetchall()))

        return self._read(run, empty=())

    def search_records(
        self, query: str, *, limit: int, before_id: str | None = None
    ) -> Result[tuple[Record, ...], AppError]:
        def run(connection: sqlite3.Connection) -> tuple[Record, ...]:
            rows = connection.execute(
                "SELECT * FROM records WHERE kind IN ('user', 'assistant', 'observation', 'tool_result') "
                "AND (instr(lower(content), lower(?)) > 0 "
                "OR instr(lower(name), lower(?)) > 0 "
                "OR (kind IN ('observation', 'tool_result') AND instr(lower(data_json), lower(?)) > 0)) "
                "AND (? IS NULL OR record_id < ?) "
                "ORDER BY record_id DESC LIMIT ?",
                (query, query, query, before_id, before_id, limit),
            )
            return tuple(_record(row) for row in rows)

        return self._read(run, empty=())

    def get_record(self, record_id: str) -> Result[Record | None, AppError]:
        def run(connection: sqlite3.Connection) -> Record | None:
            row = connection.execute(
                "SELECT * FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
            return None if row is None else _record(row)

        return self._read(run, empty=None)

    def list_timeline(
        self,
        *,
        limit: int = DEFAULT_TIMELINE_LIMIT,
        after_id: str | None = None,
        before_id: str | None = None,
    ) -> Result[tuple[TimelineItem, ...], AppError]:
        if limit <= 0:
            return Ok(())

        def run(connection: sqlite3.Connection) -> tuple[TimelineItem, ...]:
            select_timeline = "SELECT * FROM records WHERE kind IN ('user', 'assistant', 'reaction', 'error') "
            if after_id is not None:
                rows = connection.execute(
                    select_timeline + "AND record_id > ? ORDER BY record_id LIMIT ?",
                    (after_id, limit),
                ).fetchall()
            elif before_id is not None:
                rows = connection.execute(
                    select_timeline
                    + "AND record_id < ? ORDER BY record_id DESC LIMIT ?",
                    (before_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    select_timeline + "ORDER BY record_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            if after_id is None:
                rows.reverse()
            return tuple(
                item
                for row in rows
                if (item := timeline_item(_record(row))) is not None
            )

        return self._read(run, empty=())

    def schedule(self, due_at: datetime, topic: str) -> Result[None, AppError]:
        def run(connection: sqlite3.Connection) -> None:
            connection.execute(
                "INSERT INTO reflections (reflection_id, due_at, topic) VALUES (?, ?, ?)",
                (str(uuid7()), _stamp(due_at), topic),
            )

        return self._write(run)

    def next_reflection(self) -> Result[datetime | None, AppError]:
        def run(connection: sqlite3.Connection) -> datetime | None:
            row = connection.execute(
                "SELECT due_at FROM reflections WHERE wakeup_id IS NULL ORDER BY due_at LIMIT 1"
            ).fetchone()
            return None if row is None else datetime.fromisoformat(row["due_at"])

        return self._read(run, empty=None)

    def record_wakeup(
        self, now: datetime, *, heartbeat: bool, recover: bool = False
    ) -> Result[RecordedWakeup | None, AppError]:
        def run(connection: sqlite3.Connection) -> RecordedWakeup | None:
            due = connection.execute(
                "SELECT reflection_id, due_at, topic FROM reflections "
                "WHERE due_at <= ? AND (? OR wakeup_id IS NULL) ORDER BY due_at, reflection_id",
                (_stamp(now), recover),
            ).fetchall()
            if not heartbeat and not due:
                return None
            kind = RecordKind.HEARTBEAT if heartbeat else RecordKind.REFLECTION
            stamp = _stamp(now)
            wakeup_id = str(uuid7())
            row = connection.execute(
                "INSERT INTO records (record_id, kind, occurred_at, received_at, source, name, content, data_json) "
                "VALUES (?, ?, ?, ?, 'runtime', ?, '', ?) RETURNING *",
                (
                    wakeup_id,
                    kind.value,
                    stamp,
                    stamp,
                    kind.value,
                    json.dumps(
                        {"reflections": [dict(item) for item in due]},
                        ensure_ascii=False,
                    ),
                ),
            ).fetchone()
            connection.execute(
                "UPDATE reflections SET wakeup_id = ? "
                "WHERE due_at <= ? AND (? OR wakeup_id IS NULL)",
                (wakeup_id, stamp, recover),
            )
            return RecordedWakeup(_record(row), bool(due))

        return self._write(run)

    def complete_wakeup(self, wakeup_id: str) -> Result[None, AppError]:
        def run(connection: sqlite3.Connection) -> None:
            connection.execute(
                "DELETE FROM reflections WHERE wakeup_id = ?", (wakeup_id,)
            )

        return self._write(run)

    def upsert_push_subscription(
        self, subscription: PushSubscription
    ) -> Result[None, AppError]:
        def run(connection: sqlite3.Connection) -> None:
            connection.execute(
                "INSERT INTO push_subscriptions "
                "(endpoint, p256dh, auth, conversation_id, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(endpoint) DO UPDATE SET p256dh = excluded.p256dh, "
                "auth = excluded.auth, conversation_id = excluded.conversation_id, "
                "created_at = excluded.created_at",
                (
                    subscription.endpoint,
                    subscription.p256dh,
                    subscription.auth.get_secret_value(),
                    subscription.conversation_id,
                    _stamp(subscription.created_at),
                ),
            )

        return self._write(run)

    def delete_push_subscription(self, endpoint: str) -> Result[bool, AppError]:
        def run(connection: sqlite3.Connection) -> bool:
            cursor = connection.execute(
                "DELETE FROM push_subscriptions WHERE endpoint = ?", (endpoint,)
            )
            return cursor.rowcount > 0

        return self._write(run)

    def list_push_subscriptions(
        self, *, conversation_id: str | None = None
    ) -> Result[tuple[PushSubscription, ...], AppError]:
        def run(connection: sqlite3.Connection) -> tuple[PushSubscription, ...]:
            if conversation_id is None:
                rows = connection.execute(
                    "SELECT * FROM push_subscriptions "
                    "ORDER BY created_at ASC, endpoint ASC"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM push_subscriptions "
                    "WHERE conversation_id IS NULL OR conversation_id = ? "
                    "ORDER BY created_at ASC, endpoint ASC",
                    (conversation_id,),
                ).fetchall()
            return tuple(_push_subscription(row) for row in rows)

        return self._read(run, empty=())
