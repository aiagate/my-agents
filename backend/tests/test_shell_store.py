import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from flow_res import Ok

from my_agents.core.types import AppErrorKind, MessageOrigin, RecordKind, TimelineKind
from my_agents.shell.store import Store
from tests.helpers import assert_err

_NOW = datetime(2026, 11, 30, 8, tzinfo=UTC)


def _save(
    store: Store,
    kind: RecordKind,
    content: str,
    *,
    name: str = "log",
    external_id: str | None = None,
) -> str:
    result = store.append_record(
        kind,
        source="test",
        name=name,
        content=content,
        occurred_at=_NOW,
        received_at=_NOW,
        external_id=external_id,
        data_json='{"detail":"original"}',
    )
    assert isinstance(result, Ok)
    return result.value[0].record_id


def test_store_reopens_original_records_and_filters_chat_pagination(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data" / "state.db"
    store = Store(path)
    assert store.recent_records(limit=20) == Ok(())
    assert store.get_record("missing") == Ok(None)
    assert store.list_timeline(limit=-1) == Ok(())
    user_id = _save(store, RecordKind.USER, "It closes at eight.")
    obs_id = _save(
        store,
        RecordKind.OBSERVATION,
        "",
        name="location.recorded",
        external_id="event-1",
    )
    assert (
        _save(store, RecordKind.OBSERVATION, "duplicate", external_id="event-1")
        == obs_id
    )
    _save(store, RecordKind.ASSISTANT, "Got it.", name="reply")
    _save(store, RecordKind.REACTION, "👍")
    _save(store, RecordKind.ERROR, "Unavailable.")

    reopened = Store(path)
    record = reopened.get_record(obs_id)
    assert isinstance(record, Ok)
    assert record.value is not None
    assert record.value.content == ""
    assert record.value.occurred_at == _NOW
    assert json.loads(record.value.data_json) == {"detail": "original"}
    assert reopened.search_records("unavailable", limit=5) == Ok(())
    original = reopened.search_records("closes", limit=5)
    assert isinstance(original, Ok)
    assert [item.record_id for item in original.value] == [user_id]
    observations = reopened.search_records("original", limit=5)
    assert isinstance(observations, Ok)
    assert [item.record_id for item in observations.value] == [obs_id]
    page = reopened.list_timeline(limit=1)
    assert isinstance(page, Ok)
    assert page.value[0].kind is TimelineKind.ERROR
    after = reopened.list_timeline(after_id=user_id, limit=2)
    assert isinstance(after, Ok)
    assert [(item.origin, item.content) for item in after.value] == [
        (MessageOrigin.REPLY, "Got it."),
        (None, "👍"),
    ]


def test_store_persists_future_topic_and_records_due_topics_in_one_wakeup(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.db"
    store = Store(path)
    future = _NOW + timedelta(minutes=5)
    assert store.schedule(future, "interview") == Ok(None)
    reopened = Store(path)
    assert reopened.next_reflection() == Ok(future)
    assert reopened.record_wakeup(_NOW, heartbeat=False) == Ok(None)
    wakeup = reopened.record_wakeup(future, heartbeat=False)
    assert isinstance(wakeup, Ok)
    assert wakeup.value is not None
    record = wakeup.value.record
    assert wakeup.value.has_reflections
    assert record.kind is RecordKind.REFLECTION
    assert json.loads(record.data_json)["reflections"][0]["topic"] == "interview"
    assert reopened.get_record(record.record_id) == Ok(record)
    assert Store(path).next_reflection() == Ok(None)


def test_store_rejects_incompatible_schema_without_changing_it(tmp_path: Path) -> None:
    path = tmp_path / "incompatible.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA user_version = 1")
    store = Store(path)
    assert_err(
        store.list_timeline(),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible database schema version 1",
    )
    assert_err(
        store.schedule(_NOW, "lost"),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible database schema version 1",
    )
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (1,)


def test_store_reports_locked_out_path_and_invalid_schema(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    store = Store(blocked / "state.db")
    assert_err(
        store.schedule(_NOW, "unreachable"),
        kind=AppErrorKind.STORAGE,
        message_contains="File exists",
    )
    broken = Store(tmp_path / "broken.db", schema_statements=("CREATE NOT SQL",))
    assert_err(
        broken.schedule(_NOW, "unreachable"),
        kind=AppErrorKind.STORAGE,
        message_contains="syntax error",
    )


def test_read_has_empty_result_before_schema_initialization(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    path.touch()
    store = Store(path)
    assert store.list_timeline() == Ok(())
    assert store.next_reflection() == Ok(None)
    _save(store, RecordKind.USER, "First")
    assert isinstance(store.list_timeline(), Ok)
