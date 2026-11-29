import asyncio
import hashlib
import os
import sqlite3
import struct
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from flow_res import Err, Ok, Result

from my_agents.core.types import (
    AppError,
    AppErrorKind,
    IndexSyncStats,
    MemoryAccessStat,
    MemoryKind,
)
from my_agents.shell.memory_index import CURRENT_INDEX_SCHEMA_VERSION, MemoryIndex
from my_agents.shell.memory_workspace import MemoryWorkspace
from tests.helpers import assert_err

_NOW = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
_TZ = ZoneInfo("Asia/Tokyo")
_NOTES = "# Notes\n\n## First\n\nalpha content\n\n## Second\n\nbeta content\n"


def _vector(text: str, dim: int = 3) -> tuple[float, ...]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return tuple(digest[index] / 255.0 for index in range(dim))


class _FakeEmbeddings:
    def __init__(
        self,
        *,
        model: str = "fake-embed",
        dim: int = 3,
        error: AppError | None = None,
        count: int | None = None,
    ) -> None:
        self._model = model
        self._dim = dim
        self._error = error
        self._count = count
        self.requests: list[tuple[str, ...]] = []

    @property
    def model(self) -> str:
        return self._model

    async def embed(
        self, texts: Sequence[str]
    ) -> Result[tuple[tuple[float, ...], ...], AppError]:
        self.requests.append(tuple(texts))
        if self._error is not None:
            return Err(self._error)
        vectors = tuple(_vector(text, self._dim) for text in texts)
        if self._count is not None:
            if self._count <= len(vectors):
                vectors = vectors[: self._count]
            else:
                vectors = tuple(
                    _vector(f"{text}:{index}", self._dim)
                    for text in texts
                    for index in range(self._count)
                )
        return Ok(vectors)

    async def aclose(self) -> None:
        return


def _workspace(tmp_path: Path) -> MemoryWorkspace:
    workspace = MemoryWorkspace(tmp_path / "data" / "memory")
    assert isinstance(workspace.ensure_initialized(), Ok)
    return workspace


def _index(tmp_path: Path) -> MemoryIndex:
    return MemoryIndex(tmp_path / "data" / "memory_index.db")


def _write(root: Path, rel_path: str, text: str) -> Path:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _execute(db_path: Path, sql: str, parameters: tuple[object, ...] = ()) -> None:
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute(sql, parameters)


def _fetch(db_path: Path, sql: str) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(db_path)) as connection:
        return [tuple(row) for row in connection.execute(sql).fetchall()]


def _counts(index: MemoryIndex) -> tuple[int, int]:
    stats = index.stats()
    assert isinstance(stats, Ok)
    return stats.value


@pytest.mark.anyio
async def test_sync_creates_schema_and_indexes_standing_markdown(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    provider = _FakeEmbeddings()

    assert index.stats() == Ok((0, 0))

    synced = await index.sync(workspace, provider, tz=_TZ, now=_NOW)

    assert isinstance(synced, Ok)
    files, chunks = _counts(index)
    assert files == 3
    assert chunks > 0
    assert synced.value.indexed_files == files
    assert synced.value.indexed_chunks == chunks
    assert synced.value.embedded_chunks == chunks
    assert len(provider.requests) == 1
    assert len(provider.requests[0]) == chunks
    assert _fetch(db_path, "PRAGMA user_version") == [(CURRENT_INDEX_SCHEMA_VERSION,)]


@pytest.mark.anyio
async def test_sync_handles_empty_workspace_and_empty_markdown(
    tmp_path: Path,
) -> None:
    absent = MemoryWorkspace(tmp_path / "absent" / "memory")
    empty_index = MemoryIndex(tmp_path / "absent" / "memory_index.db")
    provider = _FakeEmbeddings()

    synced = await empty_index.sync(absent, provider, tz=_TZ, now=_NOW)

    assert isinstance(synced, Ok)
    assert synced.value.indexed_files == 0
    assert synced.value.indexed_chunks == 0
    assert synced.value.embedded_chunks == 0
    assert provider.requests == []

    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/empty.md", "")
    first = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    assert isinstance(first, Ok)
    files, chunks = _counts(index)
    assert files == 4
    assert first.value.indexed_chunks == chunks

    quiet = _FakeEmbeddings()
    second = await index.sync(workspace, quiet, tz=_TZ, now=_NOW)
    assert isinstance(second, Ok)
    assert second.value == IndexSyncStats(files, chunks, 0)
    assert quiet.requests == []


@pytest.mark.anyio
async def test_sync_is_incremental_across_touch_and_content_change(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    note_path = _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()

    first = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(first, Ok)
    baseline_files, baseline_chunks = _counts(index)
    assert first.value.embedded_chunks == baseline_chunks

    reopened = MemoryIndex(tmp_path / "data" / "memory_index.db")
    assert _counts(reopened) == (baseline_files, baseline_chunks)

    unchanged = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(unchanged, Ok)
    assert unchanged.value == IndexSyncStats(baseline_files, baseline_chunks, 0)
    assert len(provider.requests) == 1

    stat = note_path.stat()
    os.utime(
        note_path,
        ns=(stat.st_atime_ns + 2_000_000, stat.st_mtime_ns + 2_000_000),
    )
    touched = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(touched, Ok)
    assert touched.value == IndexSyncStats(baseline_files, baseline_chunks, 0)
    assert len(provider.requests) == 1

    _write(root, "notes/a.md", _NOTES.replace("beta content", "beta updated"))
    changed = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(changed, Ok)
    assert changed.value == IndexSyncStats(baseline_files, baseline_chunks, 1)
    assert provider.requests[-1] == ("## Second\n\nbeta updated",)


@pytest.mark.anyio
async def test_sync_deletes_removed_files_and_reembeds_missing_vectors(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    root = tmp_path / "data" / "memory"
    note_path = _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()

    await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    baseline_files, baseline_chunks = _counts(index)

    _execute(
        db_path,
        "DELETE FROM memory_embeddings WHERE chunk_id IN "
        "(SELECT chunk_id FROM memory_chunks WHERE heading = 'Second')",
    )
    repaired = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(repaired, Ok)
    assert repaired.value == IndexSyncStats(baseline_files, baseline_chunks, 1)
    assert provider.requests[-1] == ("## Second\n\nbeta content",)

    note_path.unlink()
    deleted = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(deleted, Ok)
    assert deleted.value.indexed_files == baseline_files - 1
    assert deleted.value.indexed_chunks < baseline_chunks
    assert deleted.value.embedded_chunks == 0
    assert _fetch(
        db_path,
        "SELECT COUNT(*) FROM memory_embeddings WHERE chunk_id NOT IN "
        "(SELECT chunk_id FROM memory_chunks)",
    ) == [(0,)]
    assert _fetch(
        db_path,
        "SELECT COUNT(*) FROM memory_chunks_fts WHERE chunk_id NOT IN "
        "(SELECT chunk_id FROM memory_chunks)",
    ) == [(0,)]
    searched = await index.search_hybrid(
        "beta content",
        provider,
        {},
        now=_NOW,
        token_budget=100_000,
    )
    assert isinstance(searched, Ok)
    assert all(item.chunk.rel_path != "notes/a.md" for item in searched.value)


@pytest.mark.anyio
async def test_sync_returns_errors_without_writing_partial_state(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)

    failing = _FakeEmbeddings(error=AppError(AppErrorKind.LLM, "embedding down"))
    failed = await index.sync(workspace, failing, tz=_TZ, now=_NOW)

    assert_err(
        failed,
        kind=AppErrorKind.LLM,
        message_contains="embedding down",
    )
    assert index.stats() == Ok((0, 0))

    truncated = _FakeEmbeddings(count=0)
    bad_count = await index.sync(workspace, truncated, tz=_TZ, now=_NOW)
    assert_err(
        bad_count,
        kind=AppErrorKind.LLM,
        message_contains="mismatched vector count",
    )
    assert index.stats() == Ok((0, 0))

    recovered = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    assert isinstance(recovered, Ok)
    assert _counts(index)[0] == 4

    _write(root, "notes/a.md", _NOTES.replace("alpha content", "gamma content"))
    stale = await index.sync(workspace, failing, tz=_TZ, now=_NOW)
    assert_err(stale, kind=AppErrorKind.LLM, message_contains="embedding down")
    preserved = await index.search_hybrid(
        "alpha", _FakeEmbeddings(), {}, now=_NOW, token_budget=100_000
    )
    assert isinstance(preserved, Ok)
    assert any(item.chunk.rel_path == "notes/a.md" for item in preserved.value)


@pytest.mark.anyio
async def test_sync_propagates_workspace_and_file_read_errors(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(outside)

    escaped = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    assert_err(
        escaped,
        kind=AppErrorKind.VALIDATION,
        message_contains="escapes the memory directory",
    )

    (root / "escape.md").unlink()
    (root / "broken.md").write_bytes(b"\xff")
    unreadable = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    assert_err(
        unreadable,
        kind=AppErrorKind.STORAGE,
        message_contains="codec can't decode",
    )


@pytest.mark.anyio
async def test_sync_reports_corrupt_database_errors(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    index = MemoryIndex(db_path)
    db_path.write_bytes(b"definitely not sqlite")

    synced = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    assert_err(
        synced,
        kind=AppErrorKind.STORAGE,
        message_contains="file is not a database",
    )
    assert_err(
        index.stats(),
        kind=AppErrorKind.STORAGE,
        message_contains="file is not a database",
    )


@pytest.mark.anyio
async def test_sync_reports_incompatible_schema_created_after_construction(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    index = MemoryIndex(db_path)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("CREATE TABLE legacy (value TEXT)")
        connection.execute("PRAGMA user_version = 99")

    synced = await index.sync(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)

    assert_err(
        synced,
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible memory index schema version 99",
    )


@pytest.mark.anyio
async def test_incompatible_existing_schema_errors_and_rebuild_recovers(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    db_path = tmp_path / "data" / "memory_index.db"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("CREATE TABLE legacy (value TEXT)")
        connection.execute("PRAGMA user_version = 99")
    index = MemoryIndex(db_path)
    provider = _FakeEmbeddings()

    assert_err(
        index.stats(),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible memory index schema version 99",
    )
    assert_err(
        await index.sync(workspace, provider, tz=_TZ, now=_NOW),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible memory index schema version 99",
    )
    assert_err(
        await index.search_hybrid("alpha", provider, {}, now=_NOW, token_budget=100),
        kind=AppErrorKind.STORAGE,
        message_contains="Incompatible memory index schema version 99",
    )
    assert provider.requests == [("alpha",)]

    rebuilt = await index.rebuild(workspace, provider, tz=_TZ, now=_NOW)

    assert isinstance(rebuilt, Ok)
    assert rebuilt.value.indexed_files == 4
    assert _counts(index)[0] == 4
    assert _fetch(db_path, "PRAGMA user_version") == [(CURRENT_INDEX_SCHEMA_VERSION,)]


@pytest.mark.anyio
async def test_rebuild_reindexes_a_healthy_index_and_drops_stale_wal_files(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    db_path = tmp_path / "data" / "memory_index.db"
    stale_wal = db_path.with_name("memory_index.db-wal")
    stale_shm = db_path.with_name("memory_index.db-shm")
    stale_wal.write_bytes(b"stale")
    stale_shm.write_bytes(b"stale")

    rebuilt = await index.rebuild(workspace, provider, tz=_TZ, now=_NOW)

    assert isinstance(rebuilt, Ok)
    assert rebuilt.value.indexed_files == 4
    assert not stale_wal.exists()
    assert not stale_shm.exists()
    searched = await index.search_hybrid(
        "alpha", provider, {}, now=_NOW, token_budget=100_000
    )
    assert isinstance(searched, Ok)
    assert any(item.chunk.rel_path == "notes/a.md" for item in searched.value)


@pytest.mark.anyio
async def test_rebuild_reports_unlink_failures(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    db_path = tmp_path / "data" / "directory.db"
    db_path.mkdir()
    index = MemoryIndex(db_path)

    rebuilt = await index.rebuild(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)

    assert_err(rebuilt, kind=AppErrorKind.STORAGE, message_contains="directory.db")


@pytest.mark.anyio
async def test_search_hybrid_rejects_blank_and_failing_queries(
    tmp_path: Path,
) -> None:
    index = MemoryIndex(tmp_path / "data" / "memory_index.db")
    provider = _FakeEmbeddings()

    assert_err(
        await index.search_hybrid("   ", provider, {}, now=_NOW, token_budget=100),
        kind=AppErrorKind.VALIDATION,
        message_contains="Search query is empty",
    )
    assert_err(
        await index.search_hybrid(
            "alpha",
            _FakeEmbeddings(error=AppError(AppErrorKind.LLM, "embed failed")),
            {},
            now=_NOW,
            token_budget=100,
        ),
        kind=AppErrorKind.LLM,
        message_contains="embed failed",
    )
    assert_err(
        await index.search_hybrid(
            "alpha", _FakeEmbeddings(count=2), {}, now=_NOW, token_budget=100
        ),
        kind=AppErrorKind.LLM,
        message_contains="exactly one query vector",
    )

    absent = await index.search_hybrid(
        "alpha", provider, {}, now=_NOW, token_budget=100
    )
    assert absent == Ok(())
    assert provider.requests == [("alpha",)]


@pytest.mark.anyio
async def test_search_hybrid_combines_fts_and_vector_candidates(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)

    searched = await index.search_hybrid(
        "alpha", provider, {}, now=_NOW, token_budget=100_000
    )

    assert isinstance(searched, Ok)
    rel_paths = {item.chunk.rel_path for item in searched.value}
    assert "notes/a.md" in rel_paths
    assert all(item.score > 0 for item in searched.value)
    assert searched.value == tuple(
        sorted(
            searched.value,
            key=lambda item: (
                -item.score,
                item.chunk.rel_path,
                item.chunk.start_line,
            ),
        )
    )

    _execute(
        db_path,
        "DELETE FROM memory_embeddings WHERE chunk_id IN "
        "(SELECT chunk_id FROM memory_chunks WHERE rel_path = 'notes/a.md')",
    )
    fts_only = await index.search_hybrid(
        "alpha content", provider, {}, now=_NOW, token_budget=100_000
    )
    assert isinstance(fts_only, Ok)
    assert any(item.chunk.rel_path == "notes/a.md" for item in fts_only.value)


@pytest.mark.anyio
async def test_search_hybrid_filters_kind_standing_and_limit(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)

    notes = await index.search_hybrid(
        "notes",
        provider,
        {},
        now=_NOW,
        token_budget=100_000,
        kind=MemoryKind.NOTE,
    )
    assert isinstance(notes, Ok)
    assert notes.value
    assert all(item.chunk.rel_path.startswith("notes/") for item in notes.value)

    standing_hidden = await index.search_hybrid(
        "Sora",
        provider,
        {},
        now=_NOW,
        token_budget=100_000,
        kind=MemoryKind.STANDING,
    )
    assert standing_hidden == Ok(())

    standing = await index.search_hybrid(
        "Sora",
        provider,
        {},
        now=_NOW,
        token_budget=100_000,
        kind=MemoryKind.STANDING,
        exclude_standing=False,
    )
    assert isinstance(standing, Ok)
    assert standing.value
    assert all(item.chunk.kind is MemoryKind.STANDING for item in standing.value)

    limited = await index.search_hybrid(
        "notes", provider, {}, now=_NOW, token_budget=100_000, limit=1
    )
    assert isinstance(limited, Ok)
    assert len(limited.value) == 1
    unfiltered = await index.search_hybrid(
        "notes", provider, {}, now=_NOW, token_budget=100_000
    )
    assert isinstance(unfiltered, Ok)
    assert len(unfiltered.value) > 1
    assert (
        await index.search_hybrid("notes", provider, {}, now=_NOW, token_budget=0)
    ) == Ok(())


@pytest.mark.anyio
async def test_search_hybrid_short_tokens_use_vector_scores_only(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)

    searched = await index.search_hybrid(
        "ab", provider, {}, now=_NOW, token_budget=100_000
    )

    assert isinstance(searched, Ok)
    assert searched.value
    assert all(
        item.chunk.rel_path.startswith(("notes/", "daily/")) for item in searched.value
    )


@pytest.mark.anyio
async def test_search_hybrid_reports_dimension_and_blob_corruption(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    db_path = tmp_path / "data" / "memory_index.db"
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)

    _execute(
        db_path,
        "UPDATE memory_embeddings SET dim = 4, vector_blob = ? "
        "WHERE chunk_id = (SELECT chunk_id FROM memory_chunks LIMIT 1)",
        (struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),),
    )
    assert_err(
        await index.search_hybrid("alpha", provider, {}, now=_NOW, token_budget=100),
        kind=AppErrorKind.STORAGE,
        message_contains="dimension does not match",
    )

    _execute(
        db_path,
        "UPDATE memory_embeddings SET dim = 3, vector_blob = ? "
        "WHERE chunk_id = (SELECT chunk_id FROM memory_chunks LIMIT 1)",
        (b"short",),
    )
    assert_err(
        await index.search_hybrid("alpha", provider, {}, now=_NOW, token_budget=100),
        kind=AppErrorKind.STORAGE,
        message_contains="unpack requires a buffer",
    )


@pytest.mark.anyio
async def test_search_hybrid_uses_access_statistics(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", _NOTES)
    provider = _FakeEmbeddings()
    await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    db_path = tmp_path / "data" / "memory_index.db"
    chunk_keys = [
        str(row[0])
        for row in _fetch(
            db_path,
            "SELECT chunk_key FROM memory_chunks WHERE rel_path = 'notes/a.md'",
        )
    ]
    access_stats = {
        chunk_key: MemoryAccessStat(chunk_key, 5, _NOW) for chunk_key in chunk_keys
    }

    boosted = await index.search_hybrid(
        "alpha",
        provider,
        access_stats,
        now=_NOW,
        token_budget=100_000,
        kind=MemoryKind.NOTE,
    )
    plain = await index.search_hybrid(
        "alpha",
        provider,
        {},
        now=_NOW,
        token_budget=100_000,
        kind=MemoryKind.NOTE,
    )

    assert isinstance(boosted, Ok)
    assert isinstance(plain, Ok)
    boosted_scores = {item.chunk.chunk_key: item.score for item in boosted.value}
    plain_scores = {item.chunk.chunk_key: item.score for item in plain.value}
    assert boosted_scores
    assert all(
        boosted_scores[key] > plain_scores[key]
        for key in boosted_scores
        if key in plain_scores
    )


class _GatedEmbeddings(_FakeEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        import asyncio

        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def embed(
        self, texts: Sequence[str]
    ) -> Result[tuple[tuple[float, ...], ...], AppError]:
        self.requests.append(tuple(texts))
        self.started.set()
        await self.release.wait()
        return Ok(tuple(_vector(text, self._dim) for text in texts))


@pytest.mark.anyio
async def test_sync_does_not_overwrite_newer_file_with_stale_plan(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", "# A\n\n## First\n\nold content\n")
    provider = _GatedEmbeddings()

    stale = asyncio.create_task(index.sync(workspace, provider, tz=_TZ, now=_NOW))
    await provider.started.wait()
    _write(root, "notes/a.md", "# A\n\n## First\n\nnew content\n")
    provider.release.set()
    assert isinstance(await stale, Ok)
    db_path = tmp_path / "data" / "memory_index.db"
    assert (
        _fetch(
            db_path, "SELECT content FROM memory_chunks WHERE rel_path = 'notes/a.md'"
        )
        == []
    )

    fresh = await index.sync(workspace, provider, tz=_TZ, now=_NOW)
    assert isinstance(fresh, Ok)
    searched = await index.search_hybrid(
        "new content",
        _FakeEmbeddings(),
        {},
        now=_NOW,
        token_budget=100,
        exclude_standing=False,
    )
    assert isinstance(searched, Ok)
    assert any("new content" in item.chunk.content for item in searched.value)


@pytest.mark.anyio
async def test_manual_rebuild_waits_for_inflight_sync_without_stale_data(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", "# A\n\n## First\n\nold content\n")
    provider = _GatedEmbeddings()

    running = asyncio.create_task(index.sync(workspace, provider, tz=_TZ, now=_NOW))
    await provider.started.wait()
    _write(root, "notes/a.md", "# A\n\n## First\n\nnewer content\n")
    rebuild = asyncio.create_task(
        index.rebuild(workspace, _FakeEmbeddings(), tz=_TZ, now=_NOW)
    )
    await asyncio.sleep(0)
    provider.release.set()
    assert isinstance(await running, Ok)
    rebuilt = await rebuild
    assert isinstance(rebuilt, Ok)
    searched = await index.search_hybrid(
        "newer content",
        _FakeEmbeddings(),
        {},
        now=_NOW,
        token_budget=100,
        exclude_standing=False,
    )
    assert isinstance(searched, Ok)
    assert any("newer content" in item.chunk.content for item in searched.value)
    assert not any("old content" in item.chunk.content for item in searched.value)


@pytest.mark.anyio
async def test_sync_drops_plans_for_deleted_and_rewritten_files(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    index = _index(tmp_path)
    root = tmp_path / "data" / "memory"
    path = _write(root, "notes/a.md", "# A\n\n## First\n\nold content\n")
    original = path.stat()
    provider = _GatedEmbeddings()

    deleted = asyncio.create_task(index.sync(workspace, provider, tz=_TZ, now=_NOW))
    await provider.started.wait()
    path.unlink()
    provider.release.set()
    assert isinstance(await deleted, Ok)
    db_path = tmp_path / "data" / "memory_index.db"
    assert (
        _fetch(
            db_path, "SELECT content FROM memory_chunks WHERE rel_path = 'notes/a.md'"
        )
        == []
    )

    path = _write(root, "notes/a.md", "# A\n\n## First\n\nsame content\n")
    original = path.stat()
    provider = _GatedEmbeddings()
    stale = asyncio.create_task(index.sync(workspace, provider, tz=_TZ, now=_NOW))
    await provider.started.wait()
    path.write_text("# A\n\n## First\n\nnew! content\n", encoding="utf-8")
    os.utime(
        path,
        ns=(original.st_atime_ns, original.st_mtime_ns),
    )
    provider.release.set()
    assert isinstance(await stale, Ok)
    assert (
        _fetch(
            db_path, "SELECT content FROM memory_chunks WHERE rel_path = 'notes/a.md'"
        )
        == []
    )

    provider = _GatedEmbeddings()
    error_sync = asyncio.create_task(index.sync(workspace, provider, tz=_TZ, now=_NOW))
    await provider.started.wait()
    outside = tmp_path / "outside.md"
    outside.write_text("# secret\n", encoding="utf-8")
    (root / "notes" / "escape.md").symlink_to(outside)
    provider.release.set()
    failed = await error_sync
    assert_err(
        failed,
        kind=AppErrorKind.VALIDATION,
        message_contains="escapes the memory directory",
    )
