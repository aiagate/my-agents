import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from flow_res import Ok

from my_agents.core.types import (
    AppErrorKind,
    CompactionState,
    ContextBudgetReport,
    ContextRequest,
    ConversationCounts,
    EventAction,
    EventDecision,
    EventRecord,
    EventStatus,
    MemoryAccessStat,
    MemoryAuditOp,
    MemoryAuditRecord,
    MemoryProvenance,
    MemoryRequestStatus,
    MessageOrigin,
    ProactivePolicy,
    SecretStr,
    TimelineKind,
)
from my_agents.shell.push import PushSubscription
from my_agents.shell.store import (
    CURRENT_SCHEMA_VERSION,
    MemoryBatch,
    MemoryBatchAudit,
    MemoryBatchFile,
    Store,
)
from tests.helpers import assert_err

_TABLES = {
    "conversations",
    "conversation_compactions",
    "context_requests",
    "events",
    "memory_access_stats",
    "memory_audit_log",
    "memory_batch_audits",
    "memory_batch_files",
    "memory_batches",
    "memory_requests",
    "messages",
    "push_subscriptions",
}


def _t(minutes: int = 0, *, days: int = 0) -> datetime:
    return datetime(2026, 5, 1, 10, 0, tzinfo=UTC) + timedelta(
        days=days, minutes=minutes
    )


def _record(
    event_id: str,
    conversation_id: str = "default",
    key: str | None = None,
    minutes: int = 0,
) -> EventRecord:
    when = _t(minutes)
    return EventRecord(
        event_id=event_id,
        conversation_id=conversation_id,
        idempotency_key=key or event_id,
        name="email.received",
        source="mail",
        occurred_at=when,
        received_at=when,
        status=EventStatus.RECEIVED,
        action=EventAction.IGNORE,
        reason="",
        note="",
        payload_json='{"subject":"hello"}',
        failure_reason="",
        surfaced_at=None,
    )


def _audit(
    revision_id: str,
    minutes: int = 0,
    *,
    op: MemoryAuditOp = MemoryAuditOp.APPEND,
    provenance: MemoryProvenance = MemoryProvenance.USER_TURN,
    source_turn_id: str | None = "turn_1",
) -> MemoryAuditRecord:
    return MemoryAuditRecord(
        revision_id=revision_id,
        target_path="MEMORY.md",
        op=op,
        before_text="",
        after_text=f"- {revision_id}",
        source_turn_id=source_turn_id,
        provenance=provenance,
        reason="test",
        created_at=_t(minutes),
    )


_CONCURRENT_INIT_SCRIPT = """
import sys
from datetime import UTC, datetime
from pathlib import Path

from flow_res import Ok

from my_agents.shell.store import Store

store = Store(Path(sys.argv[1]))
result = store.ensure_conversation("default", datetime(2026, 5, 1, tzinfo=UTC))
if not isinstance(result, Ok):
    print(result.error.message, file=sys.stderr)
    raise SystemExit(1)
"""


def test_uninitialized_store_reads_empty_without_creating_files(tmp_path: Path) -> None:
    db_path = tmp_path / "missing.db"
    store = Store(db_path)

    state = store.get_state("default")
    msgs = store.uncompacted_messages("default")
    filtered = store.uncompacted_messages("default", after_message_id="m-1")
    pending = store.list_pending_notes("default")
    received = store.list_received_events()
    timeline = store.list_timeline("default")
    event = store.get_event("evt_1")
    event_in = store.get_event_in("default", "evt_1")
    counts = store.counts("default")
    compaction = store.get_compaction("default")
    stats = store.list_memory_access_stats()
    audit = store.list_memory_audit()

    assert isinstance(state, Ok)
    assert state.value.epoch == 0
    assert msgs == Ok(())
    assert filtered == Ok(())
    assert pending == Ok(((), 0))
    assert received == Ok(())
    assert timeline == Ok(())
    assert event == Ok(None)
    assert event_in == Ok(None)
    assert counts == Ok(ConversationCounts(0, 0))
    assert compaction == Ok(None)
    assert stats == Ok({})
    assert audit == Ok(())
    assert not db_path.exists()


def test_read_only_open_does_not_initialize_existing_empty_database(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "empty.db"
    db_path.touch()
    store = Store(db_path)

    assert_err(
        store.get_state("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="no such table: conversations",
    )
    assert db_path.stat().st_size == 0

    written = store.ensure_conversation("default", _t())
    assert isinstance(written, Ok)
    assert written.value.conversation_id == "default"


def test_store_messages_epochs_and_reset_isolation(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    ensured = store.ensure_conversation("default", _t(0))
    assert isinstance(ensured, Ok)
    assert ensured.value.epoch == 0

    bumped = store.bump_epoch("default", _t(1))
    assert isinstance(bumped, Ok)
    assert (bumped.value.epoch, bumped.value.last_user_activity_at) == (1, _t(1))

    committed = store.commit_turn(
        "default",
        (
            ("user", MessageOrigin.USER, "first", None),
            ("assistant", MessageOrigin.REPLY, "second", None),
            ("assistant", MessageOrigin.PROACTIVE, "third", "evt_1"),
        ),
        now=_t(2),
    )
    assert isinstance(committed, Ok)
    assert len(committed.value) == 3
    assert all(UUID(message.message_id).version == 7 for message in committed.value)
    assert len({message.message_id for message in committed.value}) == 3
    assert [message.content for message in committed.value] == [
        "first",
        "second",
        "third",
    ]

    everything = store.uncompacted_messages("default")
    assert isinstance(everything, Ok)
    assert [message.content for message in everything.value] == [
        "first",
        "second",
        "third",
    ]

    after_second = store.uncompacted_messages(
        "default", after_message_id=committed.value[1].message_id
    )
    assert isinstance(after_second, Ok)
    assert [message.content for message in after_second.value] == ["third"]

    assert isinstance(
        store.commit_turn(
            "other", (("user", MessageOrigin.USER, "keep me", None),), now=_t(3)
        ),
        Ok,
    )
    assert isinstance(store.insert_event(_record("evt_d", "default")), Ok)
    assert isinstance(store.insert_event(_record("evt_o", "other")), Ok)

    counts = store.counts("default")
    assert isinstance(counts, Ok)
    assert counts.value == ConversationCounts(messages=3, events=1)

    assert isinstance(
        store.save_compaction(
            CompactionState(
                "default", "summary", committed.value[1].message_id, 2, _t(3)
            ),
            expected=None,
            expected_epoch=1,
        ),
        Ok,
    )

    deleted = store.reset_conversation("default")
    assert isinstance(deleted, Ok)
    assert deleted.value == 3

    after_reset = store.get_state("default")
    other_msgs = store.uncompacted_messages("other")
    assert isinstance(after_reset, Ok)
    assert (after_reset.value.epoch, after_reset.value.proactive_count_today) == (2, 0)
    assert isinstance(other_msgs, Ok)
    assert [m.content for m in other_msgs.value] == ["keep me"]
    assert store.get_compaction("default") == Ok(None)


def test_store_commit_turn_persists_messages_and_surfaces_events(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    assert isinstance(store.insert_event(_record("evt_1", minutes=0)), Ok)
    assert isinstance(store.insert_event(_record("evt_2", minutes=1)), Ok)
    assert isinstance(store.insert_event(_record("evt_other", "other", minutes=1)), Ok)

    committed = store.commit_turn(
        "default",
        (("user", MessageOrigin.USER, "hello", None),),
        surfaced_event_ids=("evt_1", "evt_2", "evt_other"),
        now=_t(2),
    )
    assert isinstance(committed, Ok)
    assert [message.content for message in committed.value] == ["hello"]
    assert committed.value[0].created_at == _t(2)

    surfaced = store.get_event("evt_1")
    untouched = store.get_event("evt_2")
    isolated = store.get_event_in("other", "evt_other")
    assert isinstance(surfaced, Ok)
    assert isinstance(untouched, Ok)
    assert isinstance(isolated, Ok)
    assert surfaced.value is not None
    assert untouched.value is not None
    assert isolated.value is not None
    assert surfaced.value.surfaced_at == _t(2)
    assert untouched.value.surfaced_at == _t(2)
    assert isolated.value.surfaced_at is None

    pending_after = store.list_pending_notes("default")
    assert pending_after == Ok(((), 0))


def test_store_compaction_roundtrip_and_overwrite(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.get_compaction("default") == Ok(None)
    committed = store.commit_turn(
        "default",
        (
            ("user", MessageOrigin.USER, "u", None),
            ("assistant", MessageOrigin.REPLY, "a1", None),
            ("assistant", MessageOrigin.REPLY, "a2", None),
        ),
        now=_t(0),
    )
    assert isinstance(committed, Ok)
    first_id = committed.value[1].message_id
    second_id = committed.value[2].message_id

    first = CompactionState("default", "summary v1", first_id, 2, _t(0))
    assert store.save_compaction(first, expected=None, expected_epoch=0) == Ok(None)
    assert store.get_compaction("default") == Ok(first)

    second = CompactionState("default", "summary v2", second_id, 3, _t(4))
    assert store.save_compaction(second, expected=first, expected_epoch=0) == Ok(None)
    assert store.get_compaction("default") == Ok(second)

    other_committed = store.commit_turn(
        "other", (("user", MessageOrigin.USER, "x", None),), now=_t(0)
    )
    assert isinstance(other_committed, Ok)
    other = CompactionState(
        "other", "other summary", other_committed.value[0].message_id, 1, _t(5)
    )
    assert store.save_compaction(other, expected=None, expected_epoch=0) == Ok(None)
    assert store.get_compaction("default") == Ok(second)
    assert store.get_compaction("other") == Ok(other)


def test_store_memory_access_stats_count_recalls_once_per_turn(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.list_memory_access_stats() == Ok({})

    assert isinstance(
        store.commit_turn(
            "default",
            (),
            recalled_chunk_keys=("chunk_a", "chunk_a", "chunk_b"),
            now=_t(0),
        ),
        Ok,
    )
    first_stats = store.list_memory_access_stats()
    assert isinstance(first_stats, Ok)
    assert {
        key: (stat.access_count, stat.last_accessed_at)
        for key, stat in first_stats.value.items()
    } == {"chunk_a": (1, _t(0)), "chunk_b": (1, _t(0))}

    assert isinstance(
        store.commit_turn("default", (), recalled_chunk_keys=("chunk_a",), now=_t(7)),
        Ok,
    )
    second_stats = store.list_memory_access_stats()
    assert isinstance(second_stats, Ok)
    assert second_stats.value["chunk_a"] == MemoryAccessStat("chunk_a", 2, _t(7))
    assert second_stats.value["chunk_b"] == MemoryAccessStat("chunk_b", 1, _t(0))


def test_store_memory_audit_appends_and_lists_newest_first(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.append_memory_audit(()) == Ok(None)
    assert store.list_memory_audit() == Ok(())
    assert store.list_memory_audit(limit=0) == Ok(())

    records = (
        _audit("rev_1", 0, op=MemoryAuditOp.DELETE, source_turn_id=None),
        _audit("rev_2", 1),
        _audit(
            "rev_3",
            2,
            op=MemoryAuditOp.REWRITE,
            provenance=MemoryProvenance.COMPACTION,
        ),
    )
    assert store.append_memory_audit(records) == Ok(None)

    listed = store.list_memory_audit()
    assert isinstance(listed, Ok)
    assert [record.revision_id for record in listed.value] == [
        "rev_3",
        "rev_2",
        "rev_1",
    ]
    assert listed.value[0] == records[2]
    assert listed.value[2].op is MemoryAuditOp.DELETE
    assert listed.value[2].source_turn_id is None
    assert listed.value[0].provenance is MemoryProvenance.COMPACTION

    limited = store.list_memory_audit(limit=2)
    assert isinstance(limited, Ok)
    assert [record.revision_id for record in limited.value] == ["rev_3", "rev_2"]

    assert store.list_memory_audit(limit=-1) == Ok(())


def test_store_events_idempotency_finalize_fail_and_surfacing(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    policy = ProactivePolicy(5, 0, 0, 0)
    rec = _record("evt_1", key="same-key")
    first = store.insert_event(rec)
    duplicate = store.insert_event(_record("evt_2", key="same-key"))
    assert isinstance(first, Ok)
    assert isinstance(duplicate, Ok)
    assert duplicate.value.event_id == "evt_1"

    speak_no_note = EventDecision(
        action=EventAction.SPEAK,
        message="換気をしてください。",
        note="",
        reason="temp_high",
    )
    committed = store.finalize_event(
        "default",
        "evt_1",
        speak_no_note,
        received_epoch=0,
        now=_t(5),
        policy=policy,
    )
    assert isinstance(committed, Ok)
    assert committed.value.action is EventAction.SPEAK
    assert committed.value.note == "換気をしてください。"
    assert committed.value.message is not None

    loaded = store.get_event_in("default", "evt_1")
    wrong_conv = store.get_event_in("other", "evt_1")
    assert isinstance(loaded, Ok)
    assert loaded.value is not None
    assert loaded.value.surfaced_at == _t(5)
    assert wrong_conv == Ok(None)

    assert isinstance(store.insert_event(_record("evt_3", minutes=6)), Ok)
    same_day_speak = store.finalize_event(
        "default",
        "evt_3",
        EventDecision(
            action=EventAction.SPEAK, message="2nd alert", note="n", reason="r"
        ),
        received_epoch=0,
        now=_t(6),
        policy=policy,
    )
    assert isinstance(same_day_speak, Ok)
    state_after = store.get_state("default")
    assert isinstance(state_after, Ok)
    assert state_after.value.proactive_count_today == 2

    assert isinstance(store.insert_event(_record("evt_4", minutes=7)), Ok)
    next_day_speak = store.finalize_event(
        "default",
        "evt_4",
        EventDecision(
            action=EventAction.SPEAK, message="next day", note="n", reason="  "
        ),
        received_epoch=0,
        now=_t(7, days=1),
        policy=policy,
    )
    assert isinstance(next_day_speak, Ok)
    assert next_day_speak.value.reason == "evaluated"

    assert isinstance(store.insert_event(_record("evt_note", minutes=8)), Ok)
    downgraded = store.finalize_event(
        "default",
        "evt_note",
        speak_no_note,
        received_epoch=99,
        now=_t(8, days=1),
        policy=policy,
    )
    assert isinstance(downgraded, Ok)
    assert (downgraded.value.action, downgraded.value.reason) == (
        EventAction.NOTE,
        "epoch_conflict",
    )

    assert isinstance(store.commit_turn("default", (), now=_t(9)), Ok)
    noted = store.commit_turn(
        "default", (), surfaced_event_ids=("evt_note",), now=_t(9)
    )
    assert isinstance(noted, Ok)
    note_row = store.get_event("evt_note")
    assert isinstance(note_row, Ok)
    assert note_row.value is not None
    assert note_row.value.surfaced_at == _t(9)

    assert isinstance(store.insert_event(_record("evt_fail", minutes=10)), Ok)
    assert isinstance(store.fail_event("default", "evt_fail", "upstream timeout"), Ok)
    failed = store.get_event("evt_fail")
    assert isinstance(failed, Ok)
    assert failed.value is not None
    assert (failed.value.status, failed.value.failure_reason) == (
        EventStatus.FAILED,
        "upstream timeout",
    )

    pending = store.list_pending_notes("default")
    timeline = store.list_timeline("default")
    assert pending == Ok(((), 0))
    assert isinstance(timeline, Ok)
    failed_items = [
        item for item in timeline.value if item.kind is TimelineKind.EVENT_FAILED
    ]
    assert [item.item_id for item in failed_items] == ["evt_fail"]


def test_store_rejects_incompatible_schema_and_corrupt_rows(tmp_path: Path) -> None:
    bad_ver_db = tmp_path / "old.db"
    with closing(sqlite3.connect(bad_ver_db)) as conn:
        conn.execute("CREATE TABLE legacy (id TEXT)")
    bad_store = Store(bad_ver_db)
    assert_err(
        bad_store.get_state("default"),
        kind=AppErrorKind.STORAGE,
        message_contains=f"expected {CURRENT_SCHEMA_VERSION}",
    )
    assert_err(
        bad_store.ensure_conversation("default", _t()),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible database schema",
    )

    corrupt_db = tmp_path / "corrupt.db"
    good_store = Store(corrupt_db)
    assert isinstance(good_store.ensure_conversation("default", _t()), Ok)
    reopened = Store(corrupt_db)
    assert isinstance(reopened.get_state("default"), Ok)
    with closing(sqlite3.connect(corrupt_db)) as conn:
        conn.execute(
            "INSERT INTO messages "
            "(message_id, conversation_id, role, origin, content, created_at) "
            "VALUES ('01960000-0000-7000-8000-000000000001', 'default', 'system', "
            "'reply', 'x', '2026-05-01T00:00:00+00:00')"
        )
        conn.commit()
    assert_err(
        good_store.uncompacted_messages("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="Input should be 'user' or 'assistant'",
    )

    with closing(sqlite3.connect(corrupt_db)) as conn:
        conn.execute("DELETE FROM messages")
        conn.execute(
            "INSERT INTO messages "
            "(message_id, conversation_id, role, origin, content, created_at) "
            "VALUES ('01960000-0000-7000-8000-000000000002', 'default', 'user', "
            "'user', 'x', X'0102')"
        )
        conn.commit()
    assert_err(
        good_store.uncompacted_messages("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="created_at",
    )

    readonly_missing = Store(tmp_path / "unwritable" / "x.db")
    with patch("sqlite3.connect", side_effect=sqlite3.OperationalError("locked")):
        assert_err(
            readonly_missing.ensure_conversation("default", _t()),
            kind=AppErrorKind.STORAGE,
            message_contains="locked",
        )


def test_late_incompatible_schema_returns_storage_error(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = Store(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE legacy (id TEXT)")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()

    assert_err(
        store.ensure_conversation("default", _t()),
        kind=AppErrorKind.STORAGE,
        message_contains=(
            f"Incompatible database schema version 1 "
            f"(expected {CURRENT_SCHEMA_VERSION})"
        ),
    )
    with closing(sqlite3.connect(db_path)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
    assert tables == ["legacy"]


def test_mid_ddl_failure_rolls_back_atomically_and_recovers(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = Store(
        db_path,
        schema_statements=("CREATE TABLE probe (id INTEGER)", "NOT_A_STATEMENT"),
    )
    failure = store.ensure_conversation("default", _t())
    assert_err(failure, kind=AppErrorKind.STORAGE, message_contains="syntax error")

    with closing(sqlite3.connect(db_path)) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert tables == []
    assert version == 0

    recovered = Store(db_path).ensure_conversation("default", _t(1))
    assert isinstance(recovered, Ok)
    assert recovered.value.conversation_id == "default"
    with closing(sqlite3.connect(db_path)) as conn:
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert names == _TABLES
    assert version == CURRENT_SCHEMA_VERSION


def test_v5_database_missing_table_returns_storage_error_without_recreating(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state.db"
    store = Store(db_path)
    assert isinstance(store.ensure_conversation("default", _t()), Ok)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TABLE events")
        conn.commit()

    corrupted = Store(db_path)
    assert_err(
        corrupted.insert_event(_record("evt_1")),
        kind=AppErrorKind.STORAGE,
        message_contains="no such table: events",
    )
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    assert tables == _TABLES - {"events"}


def test_initialized_v5_database_skips_ddl_on_normal_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = Store(db_path)
    assert isinstance(store.ensure_conversation("default", _t()), Ok)
    reopened = Store(db_path, schema_statements=("NOT_A_STATEMENT",))
    committed = reopened.commit_turn(
        "default",
        (("user", MessageOrigin.USER, "hello", None),),
        now=_t(1),
    )
    assert isinstance(committed, Ok)
    assert [message.content for message in committed.value] == ["hello"]
    persisted = store.uncompacted_messages("default")
    assert isinstance(persisted, Ok)
    assert [message.content for message in persisted.value] == ["hello"]


def test_store_lists_conversations_with_counts_preview_and_order(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")

    empty = store.list_conversations()
    zero = store.list_conversations(limit=0)
    negative = store.list_conversations(limit=-1)
    assert empty == Ok(())
    assert zero == Ok(())
    assert negative == Ok(())

    assert isinstance(store.ensure_conversation("alpha", _t(0)), Ok)
    assert isinstance(store.ensure_conversation("beta", _t(0)), Ok)
    assert isinstance(store.ensure_conversation("aardvark", _t(0)), Ok)
    assert isinstance(store.ensure_conversation("gamma", _t(0)), Ok)
    assert isinstance(
        store.commit_turn(
            "alpha",
            (("user", MessageOrigin.USER, "  hello\n\tworld  ", None),),
            now=_t(1),
        ),
        Ok,
    )
    assert isinstance(store.insert_event(_record("evt_alpha", "alpha", minutes=2)), Ok)
    assert isinstance(
        store.commit_turn(
            "gamma",
            (("assistant", MessageOrigin.PROACTIVE, "later", "evt_g"),),
            now=_t(3),
        ),
        Ok,
    )

    listed = store.list_conversations(limit=10)
    assert isinstance(listed, Ok)
    assert [summary.conversation_id for summary in listed.value] == [
        "gamma",
        "alpha",
        "aardvark",
        "beta",
    ]
    gamma, alpha, _aardvark, beta = listed.value
    assert (gamma.message_count, gamma.event_count) == (1, 0)
    assert gamma.last_message_preview == "later"
    assert gamma.last_message_origin is MessageOrigin.PROACTIVE
    assert (alpha.message_count, alpha.event_count) == (1, 1)
    assert alpha.last_message_preview == "hello world"
    assert alpha.last_message_origin is MessageOrigin.USER
    assert alpha.updated_at == _t(2)
    assert beta.last_message_preview == ""
    assert beta.last_message_origin is None
    assert beta.updated_at == _t(0)

    limited = store.list_conversations(limit=2)
    assert isinstance(limited, Ok)
    assert [summary.conversation_id for summary in limited.value] == [
        "gamma",
        "alpha",
    ]


def test_store_push_subscriptions_upsert_list_and_delete(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")

    assert store.list_push_subscriptions() == Ok(())

    global_sub = PushSubscription(
        endpoint="https://push.example.com/a",
        p256dh="p256dh-a",
        auth=SecretStr("auth-a"),
        created_at=_t(0),
    )
    default_sub = PushSubscription(
        endpoint="https://push.example.com/b",
        p256dh="p256dh-b",
        auth=SecretStr("auth-b"),
        created_at=_t(1),
        conversation_id="default",
    )
    other_sub = PushSubscription(
        endpoint="https://push.example.com/c",
        p256dh="p256dh-c",
        auth=SecretStr("auth-c"),
        created_at=_t(2),
        conversation_id="other",
    )
    for subscription in (global_sub, default_sub, other_sub):
        assert isinstance(store.upsert_push_subscription(subscription), Ok)

    all_subs = store.list_push_subscriptions()
    assert isinstance(all_subs, Ok)
    assert [sub.endpoint for sub in all_subs.value] == [
        "https://push.example.com/a",
        "https://push.example.com/b",
        "https://push.example.com/c",
    ]
    assert all_subs.value[0].conversation_id is None
    assert all_subs.value[0].auth.get_secret_value() == "auth-a"

    for_default = store.list_push_subscriptions(conversation_id="default")
    assert isinstance(for_default, Ok)
    assert [sub.endpoint for sub in for_default.value] == [
        "https://push.example.com/a",
        "https://push.example.com/b",
    ]

    updated = PushSubscription(
        endpoint="https://push.example.com/a",
        p256dh="p256dh-new",
        auth=SecretStr("auth-new"),
        created_at=_t(3),
        conversation_id="default",
    )
    assert isinstance(store.upsert_push_subscription(updated), Ok)
    reloaded = store.list_push_subscriptions(conversation_id="default")
    assert isinstance(reloaded, Ok)
    assert reloaded.value[1].endpoint == "https://push.example.com/a"
    assert reloaded.value[1].p256dh == "p256dh-new"
    assert reloaded.value[1].auth.get_secret_value() == "auth-new"
    assert reloaded.value[1].conversation_id == "default"
    assert reloaded.value[1].created_at == _t(3)

    assert isinstance(store.delete_push_subscription("https://push.example.com/a"), Ok)
    deleted = store.delete_push_subscription("https://push.example.com/a")
    assert isinstance(deleted, Ok)
    assert deleted.value is False
    remaining = store.list_push_subscriptions()
    assert isinstance(remaining, Ok)
    assert [sub.endpoint for sub in remaining.value] == [
        "https://push.example.com/b",
        "https://push.example.com/c",
    ]
    assert store.delete_push_subscription("https://push.example.com/b") == Ok(True)


def test_concurrent_first_time_initialization_from_two_processes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state.db"
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _CONCURRENT_INIT_SCRIPT, str(db_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
        )
        for _ in range(2)
    ]
    outputs = [process.communicate(timeout=30) for process in processes]
    assert [process.returncode for process in processes] == [0, 0]
    assert [stderr for _stdout, stderr in outputs] == ["", ""]

    with closing(sqlite3.connect(db_path)) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        conversations = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    assert integrity == "ok"
    assert version == CURRENT_SCHEMA_VERSION
    assert conversations == 1
    assert tables == _TABLES


def test_store_lists_pending_notes_with_total_count(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.list_pending_notes("default") == Ok(((), 0))

    for index in range(3):
        assert isinstance(
            store.insert_event(
                replace(
                    _record(f"note_{index}", minutes=index),
                    action=EventAction.NOTE,
                    note=f"note {index}",
                )
            ),
            Ok,
        )
    assert isinstance(
        store.insert_event(
            replace(
                _record("note_surfaced", minutes=5),
                action=EventAction.NOTE,
                surfaced_at=_t(6),
            )
        ),
        Ok,
    )
    assert isinstance(store.insert_event(_record("speak_event", minutes=6)), Ok)
    assert isinstance(
        store.insert_event(
            replace(
                _record("note_other", conversation_id="other", minutes=7),
                action=EventAction.NOTE,
            )
        ),
        Ok,
    )

    listed = store.list_pending_notes("default")
    assert isinstance(listed, Ok)
    events, total = listed.value
    assert total == 3
    assert [event.event_id for event in events] == ["note_2", "note_1", "note_0"]

    limited = store.list_pending_notes("default", limit=2)
    assert isinstance(limited, Ok)
    assert [event.event_id for event in limited.value[0]] == ["note_2", "note_1"]
    assert limited.value[1] == 3

    resurfaced = store.commit_turn(
        "default", (), surfaced_event_ids=("note_2",), now=_t(8)
    )
    assert isinstance(resurfaced, Ok)
    after_surface = store.list_pending_notes("default")
    assert after_surface == Ok((tuple(events[1:]), 2))


def test_store_timeline_union_orders_filters_and_caps(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.list_timeline("default") == Ok(())
    assert store.list_timeline("default", limit=0) == Ok(())

    assert isinstance(store.ensure_conversation("default", _t(0)), Ok)
    appended = store.commit_turn(
        "default",
        (
            ("user", MessageOrigin.USER, "first", None),
            ("assistant", MessageOrigin.REPLY, "second", None),
        ),
        now=_t(0),
    )
    assert isinstance(appended, Ok)
    note = replace(
        _record("01960000-0000-7000-8000-000000000010", minutes=1),
        status=EventStatus.COMPLETED,
        action=EventAction.NOTE,
        note="ambient note",
    )
    no_note = replace(
        _record("01960000-0000-7000-8000-000000000011", minutes=2),
        status=EventStatus.COMPLETED,
        action=EventAction.NOTE,
        note="",
    )
    spoken = replace(
        _record("01960000-0000-7000-8000-000000000012", minutes=3),
        status=EventStatus.COMPLETED,
        action=EventAction.SPEAK,
    )
    failed = replace(
        _record("01960000-0000-7000-8000-000000000013", minutes=4),
        status=EventStatus.FAILED,
        failure_reason="worker exploded",
    )
    for record in (note, no_note, spoken, failed):
        assert isinstance(store.insert_event(record), Ok)

    timeline = store.list_timeline("default", limit=50)
    assert isinstance(timeline, Ok)
    items = timeline.value
    assert len(items) == 5
    assert [item.item_id for item in items] == sorted(item.item_id for item in items)
    assert spoken.event_id not in {item.item_id for item in items}
    by_id = {item.item_id: item for item in items}
    assert by_id[note.event_id].content == "ambient note"
    assert by_id[no_note.event_id].content == "email.received"
    assert by_id[failed.event_id].kind is TimelineKind.EVENT_FAILED
    assert by_id[failed.event_id].content == "worker exploded"
    assert by_id[failed.event_id].origin is None
    assert by_id[appended.value[0].message_id].origin is MessageOrigin.USER
    assert by_id[appended.value[0].message_id].kind is TimelineKind.TURN

    limited = store.list_timeline("default", limit=2)
    assert limited == Ok(tuple(items[-2:]))
    after = store.list_timeline("default", after_id=items[1].item_id)
    assert after == Ok(tuple(items[2:]))
    after_missing = store.list_timeline(
        "default", after_id="ffffffff-ffff-7fff-8fff-ffffffffffff"
    )
    assert after_missing == Ok(())
    assert store.list_timeline("other") == Ok(())


def test_store_upsert_conversations_and_event_collisions(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    ensured = store.ensure_conversation("default", _t(0))
    again = store.ensure_conversation("default", _t(1))
    assert isinstance(ensured, Ok)
    assert ensured.value.epoch == 0
    assert again == ensured

    bumped = store.bump_epoch("default", _t(2))
    bumped_again = store.bump_epoch("default", _t(3))
    assert isinstance(bumped, Ok)
    assert isinstance(bumped_again, Ok)
    assert bumped.value.epoch == 1
    assert bumped_again.value.epoch == 2
    assert bumped_again.value.last_user_activity_at == _t(3)

    assert isinstance(store.insert_event(_record("evt_1", key="k1")), Ok)
    collision = store.insert_event(_record("evt_1", key="k2"))
    assert_err(
        collision,
        kind=AppErrorKind.STORAGE,
        message_contains="UNIQUE constraint failed: events.event_id",
    )


def test_store_insert_event_not_found_and_missing_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = Store(db_path)
    assert isinstance(store.ensure_conversation("default", _t(0)), Ok)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TRIGGER skip_events BEFORE INSERT ON events "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
        conn.commit()
    assert_err(
        store.insert_event(_record("evt_ignored")),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Event not found after insert: evt_ignored",
    )

    missing = store.finalize_event(
        "default",
        "evt_missing",
        EventDecision(action=EventAction.SPEAK, message="hello", reason="r"),
        received_epoch=0,
        now=_t(1),
        policy=ProactivePolicy(5, 0, 0, 0),
    )
    assert_err(missing, kind=AppErrorKind.NOT_FOUND, message_contains="evt_missing")
    assert store.counts("default") == Ok(ConversationCounts(messages=0, events=0))
    state = store.get_state("default")
    assert isinstance(state, Ok)
    assert state.value.proactive_count_today == 0

    assert_err(
        store.fail_event("default", "evt_missing", "boom"),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="evt_missing",
    )


def test_store_conversation_upserts_report_missing_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = Store(db_path)
    assert isinstance(store.ensure_conversation("seed", _t(0)), Ok)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DELETE FROM conversations")
        conn.execute(
            "CREATE TRIGGER skip_conversations BEFORE INSERT ON conversations "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
        conn.commit()
    assert_err(
        store.ensure_conversation("default", _t(0)),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Conversation not found: default",
    )
    assert_err(
        store.bump_epoch("default", _t(0)),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Conversation not found: default",
    )


def test_store_finalize_and_fail_event_guard_conversation(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert isinstance(store.insert_event(_record("evt_1")), Ok)
    missing = store.finalize_event(
        "other",
        "evt_1",
        EventDecision(action=EventAction.NOTE, note="n", reason="r"),
        received_epoch=0,
        now=_t(1),
        policy=ProactivePolicy(5, 0, 0, 0),
    )
    assert_err(missing, kind=AppErrorKind.NOT_FOUND, message_contains="evt_1")
    assert_err(
        store.fail_event("other", "evt_1", "boom"),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="evt_1",
    )


def test_store_list_received_events_returns_pending_envelopes_with_epochs(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    now = _t(0)
    assert isinstance(store.ensure_conversation("conv_a", now), Ok)
    assert isinstance(store.bump_epoch("conv_a", now), Ok)
    assert isinstance(store.ensure_conversation("conv_b", now), Ok)
    assert isinstance(
        store.insert_event(
            replace(
                _record("evt_1", conversation_id="conv_a", minutes=1),
                status=EventStatus.RECEIVED,
            )
        ),
        Ok,
    )
    assert isinstance(
        store.insert_event(
            replace(
                _record("evt_2", conversation_id="conv_b", minutes=5),
                status=EventStatus.RECEIVED,
            )
        ),
        Ok,
    )
    assert isinstance(
        store.insert_event(
            replace(
                _record("evt_done", minutes=2),
                status=EventStatus.COMPLETED,
                action=EventAction.NOTE,
            )
        ),
        Ok,
    )

    listed = store.list_received_events()
    assert isinstance(listed, Ok)
    assert len(listed.value) == 2
    first, second = listed.value
    assert (first.envelope.event_id, first.envelope.conversation_id, first.epoch) == (
        "evt_1",
        "conv_a",
        1,
    )
    assert (
        second.envelope.event_id,
        second.envelope.conversation_id,
        second.epoch,
    ) == (
        "evt_2",
        "conv_b",
        0,
    )
    assert first.envelope.payload_json == '{"subject":"hello"}'


def test_store_memory_requests_follow_user_receipt_order(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    assert store.list_pending_memory_requests() == Ok(())
    assert store.promote_reserved_memory_requests() == Ok(0)
    assert store.get_context_request("default") == Ok(None)
    assert store.prepared_memory_batches() == Ok(())

    first = store.append_messages(
        "default",
        (("user", MessageOrigin.USER, "first", None),),
        _t(0),
        reserve_memory=True,
    )
    assert isinstance(first, Ok)
    first_id = first.value[0].message_id
    reserved = store.list_pending_memory_requests()
    assert isinstance(reserved, Ok)
    assert [request.request_id for request in reserved.value] == [first_id]
    assert reserved.value[0].user_message_id == first_id
    assert reserved.value[0].assistant_message_id is None
    assert reserved.value[0].status is MemoryRequestStatus.RESERVED
    assert reserved.value[0].surfaced_event_ids == ()

    second = store.append_messages(
        "other",
        (("user", MessageOrigin.USER, "second", None),),
        _t(1),
        reserve_memory=True,
    )
    assert isinstance(second, Ok)
    second_id = second.value[0].message_id
    assert first_id < second_id

    early_reply = store.commit_turn(
        "other",
        (("assistant", MessageOrigin.REPLY, "second reply", None),),
        now=_t(2),
        surfaced_event_ids=("evt_1",),
        memory_request_id=second_id,
    )
    assert isinstance(early_reply, Ok)
    ordered = store.list_pending_memory_requests()
    assert isinstance(ordered, Ok)
    assert [request.request_id for request in ordered.value] == [first_id, second_id]
    assert ordered.value[0].status is MemoryRequestStatus.RESERVED
    assert ordered.value[1].status is MemoryRequestStatus.READY
    assert ordered.value[1].assistant_message_id == early_reply.value[0].message_id
    assert ordered.value[1].surfaced_event_ids == ("evt_1",)

    late_reply = store.commit_turn(
        "default",
        (("assistant", MessageOrigin.REPLY, "first reply", None),),
        now=_t(3),
        memory_request_id=first_id,
    )
    assert isinstance(late_reply, Ok)
    ready = store.list_pending_memory_requests()
    assert isinstance(ready, Ok)
    assert [request.request_id for request in ready.value] == [first_id, second_id]
    assert all(request.status is MemoryRequestStatus.READY for request in ready.value)

    assert store.release_memory_request(first_id) == Ok(None)
    unchanged = store.list_pending_memory_requests()
    assert isinstance(unchanged, Ok)
    assert unchanged.value[0].assistant_message_id == late_reply.value[0].message_id

    assert store.release_memory_request(second_id) == Ok(None)
    assert store.promote_reserved_memory_requests() == Ok(0)
    assert store.release_memory_request("missing") == Ok(None)

    batch = MemoryBatch(
        "batch_1",
        first_id,
        "default",
        _t(4),
        (MemoryBatchFile(0, "daily/2026-05-01.md", "", "## section\n\n- one\n"),),
        (
            MemoryBatchAudit(
                0,
                "daily/2026-05-01.md",
                MemoryAuditOp.APPEND,
                "",
                "## section\n\n- one\n",
                first_id,
                MemoryProvenance.USER_TURN,
                "reason",
            ),
        ),
    )
    assert store.save_memory_batch(batch) == Ok(None)
    prepared = store.prepared_memory_batches(request_id=first_id)
    assert isinstance(prepared, Ok)
    assert prepared.value == (batch,)
    assert store.commit_memory_batch(batch, _t(5)) == Ok(None)
    assert store.commit_memory_batch(batch, _t(6)) == Ok(None)
    audits = store.list_memory_audit()
    assert isinstance(audits, Ok)
    assert len(audits.value) == 1
    assert audits.value[0].revision_id == "batch_1:0000"
    assert store.prepared_memory_batches() == Ok(())

    assert store.fail_memory_request(second_id, "boom", _t(7)) == Ok(None)
    assert store.list_pending_memory_requests() == Ok(())
    assert_err(
        store.complete_memory_request("missing", _t(7)),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Memory request not found",
    )
    assert_err(
        store.fail_memory_request("missing", "boom", _t(7)),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Memory request not found",
    )
    assert_err(
        store.append_messages("default", (), _t(7), reserve_memory=True),
        kind=AppErrorKind.STORAGE,
        message_contains="exactly one user entry",
    )
    plain = store.append_messages(
        "default",
        (("assistant", MessageOrigin.REPLY, "plain", None),),
        _t(8),
    )
    assert isinstance(plain, Ok)
    assert store.promote_reserved_memory_requests() == Ok(0)


def test_store_context_request_persists_main_request_snapshot(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    budget = ContextBudgetReport(1, 2, 3, 4, 5, 15, 100)
    context = ContextRequest(
        conversation_id="default",
        request_id="req_1",
        epoch=0,
        stable_prefix="stable prefix",
        rolling_summary="summary",
        turn_context="turn context",
        event_section="events",
        recalled_chunk_ids=("chunk_1",),
        budget=budget,
        omitted_events=1,
        compacted_until_message_id=None,
        created_at=_t(4),
    )
    assert store.save_context_request(context) == Ok(None)
    assert store.get_context_request("default") == Ok(context)
    assert store.save_context_request(replace(context, request_id="req_2")) == Ok(None)
    assert store.get_context_request("default") == Ok(
        replace(context, request_id="req_2")
    )

    assert isinstance(store.ensure_conversation("default", _t(0)), Ok)
    reserved = store.append_messages(
        "default",
        (("user", MessageOrigin.USER, "stale", None),),
        _t(1),
        reserve_memory=True,
    )
    assert isinstance(reserved, Ok)
    stale_request_id = reserved.value[0].message_id
    assert store.promote_reserved_memory_requests() == Ok(1)
    stale_batch = MemoryBatch(
        "batch_stale",
        stale_request_id,
        "default",
        _t(1),
        (MemoryBatchFile(0, "daily/stale.md", "", "stale\n"),),
        (
            MemoryBatchAudit(
                0,
                "daily/stale.md",
                MemoryAuditOp.APPEND,
                "",
                "stale\n",
                stale_request_id,
                MemoryProvenance.USER_TURN,
                "stale",
            ),
        ),
    )
    assert store.save_memory_batch(stale_batch) == Ok(None)
    audit_before = store.list_memory_audit(limit=50)
    assert isinstance(audit_before, Ok)
    assert isinstance(store.reset_conversation("default"), Ok)
    assert store.commit_memory_batch(stale_batch, _t(7)) == Ok(None)
    assert store.list_memory_audit(limit=50) == audit_before
    assert store.get_context_request("default") == Ok(None)
    assert store.list_pending_memory_requests() == Ok(())
    assert store.prepared_memory_batches() == Ok(())


def test_store_compaction_rejects_stale_generations(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    committed = store.commit_turn(
        "default",
        (
            ("user", MessageOrigin.USER, "u", None),
            ("assistant", MessageOrigin.REPLY, "a", None),
        ),
        now=_t(0),
    )
    assert isinstance(committed, Ok)
    first = CompactionState(
        "default", "summary", committed.value[1].message_id, 2, _t(1)
    )
    assert store.save_compaction(first, expected=None, expected_epoch=0) == Ok(None)

    assert_err(
        store.save_compaction(first, expected=None, expected_epoch=0),
        kind=AppErrorKind.CONFLICT,
        message_contains="Compaction state changed",
    )
    assert_err(
        store.save_compaction(
            replace(first, summary_text="new"), expected=first, expected_epoch=1
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="epoch changed",
    )
    assert_err(
        store.save_compaction(
            replace(first, compacted_until_message_id="missing"),
            expected=first,
            expected_epoch=0,
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="watermark no longer exists",
    )
    assert_err(
        store.save_compaction(first, expected=first, expected_epoch=0),
        kind=AppErrorKind.CONFLICT,
        message_contains="did not advance",
    )
    assert isinstance(store.reset_conversation("default"), Ok)
    assert store.get_compaction("default") == Ok(None)
    assert_err(
        store.save_compaction(first, expected=None, expected_epoch=0),
        kind=AppErrorKind.CONFLICT,
        message_contains="epoch changed",
    )
    assert_err(
        store.save_compaction(
            CompactionState("missing", "summary", "m", 1, _t(1)),
            expected=None,
            expected_epoch=0,
        ),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Conversation not found",
    )
