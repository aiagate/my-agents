import asyncio
import hashlib
import json
import re
import sqlite3
import struct
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from pathlib import Path

from flow_res import Err, Ok, Result, is_err
from pydantic import TypeAdapter

from my_agents.core.context import estimate_tokens
from my_agents.core.memory import (
    chunk_markdown,
    cosine_similarity,
    memory_kind_for_path,
    rank_and_pack_memories,
)
from my_agents.core.types import (
    AppError,
    AppErrorKind,
    IndexSyncStats,
    MemoryAccessStat,
    MemoryChunk,
    MemoryKind,
    RankedMemory,
)
from my_agents.shell.embeddings import EmbeddingProvider
from my_agents.shell.memory_workspace import MemoryWorkspace

CURRENT_INDEX_SCHEMA_VERSION = 1

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS indexed_files (
        rel_path TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        mtime_ns INTEGER NOT NULL,
        size_bytes INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        indexed_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_chunks (
        chunk_id TEXT PRIMARY KEY,
        chunk_key TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        kind TEXT NOT NULL,
        heading TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL,
        occurred_at TEXT,
        importance REAL NOT NULL,
        chunk_sha256 TEXT NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts USING fts5(
        chunk_id UNINDEXED,
        rel_path,
        heading,
        content,
        tokenize='trigram'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_embeddings (
        chunk_id TEXT PRIMARY KEY REFERENCES memory_chunks(chunk_id)
            ON DELETE CASCADE,
        model TEXT NOT NULL,
        dim INTEGER NOT NULL,
        vector_blob BLOB NOT NULL
    )
    """,
)

_CHUNK = TypeAdapter(MemoryChunk)
_TAGS = TypeAdapter(tuple[str, ...])


@dataclass(frozen=True, slots=True)
class _FilePlan:
    rel_path: str
    path: Path
    kind: MemoryKind
    mtime_ns: int
    size_bytes: int
    sha256: str
    chunks: tuple[MemoryChunk, ...]
    rewrite: bool


@dataclass(frozen=True, slots=True)
class _Scan:
    deleted: tuple[str, ...]
    files: tuple[_FilePlan, ...]
    cached: tuple[tuple[str, tuple[float, ...]], ...]


@dataclass(frozen=True, slots=True)
class _Candidates:
    fts_ids: tuple[str, ...]
    chunks: tuple[MemoryChunk, ...]
    vectors: tuple[tuple[str, tuple[float, ...]], ...]


_EMPTY_CANDIDATES = _Candidates((), (), ())


def _storage(message: str) -> AppError:
    return AppError(AppErrorKind.STORAGE, message)


def _validation(message: str) -> AppError:
    return AppError(AppErrorKind.VALIDATION, message)


def _llm(message: str) -> AppError:
    return AppError(AppErrorKind.LLM, message)


def _check_version(version: int, tables: int) -> None:
    if version == CURRENT_INDEX_SCHEMA_VERSION:
        return
    if version == 0 and tables == 0:
        return
    raise ValueError(
        f"Incompatible memory index schema version {version} (expected "
        f"{CURRENT_INDEX_SCHEMA_VERSION}). Remove the old index database or "
        "choose a fresh DATA_DIR."
    )


def _require_supported_version(connection: sqlite3.Connection) -> None:
    row = connection.execute(
        "SELECT (SELECT user_version FROM pragma_user_version), "
        "(SELECT COUNT(*) FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%')"
    ).fetchone()
    _check_version(int(row[0]), int(row[1]))


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes, dim: int) -> tuple[float, ...]:
    return struct.unpack(f"<{dim}f", blob)


def _fts_match(query: str) -> str | None:
    tokens = [token for token in re.findall(r"\w+", query) if len(token) >= 3]
    if not tokens:
        return None
    return " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)


def _chunk(row: sqlite3.Row) -> MemoryChunk:
    return _CHUNK.validate_python(
        {
            "chunk_id": row["chunk_id"],
            "chunk_key": row["chunk_key"],
            "rel_path": row["rel_path"],
            "kind": row["kind"],
            "heading": row["heading"],
            "start_line": row["start_line"],
            "end_line": row["end_line"],
            "content": row["content"],
            "tags": _TAGS.validate_json(row["tags_json"]),
            "occurred_at": row["occurred_at"],
            "importance": row["importance"],
            "chunk_sha256": row["chunk_sha256"],
        }
    )


class MemoryIndex:
    def __init__(self, db_path: Path) -> None:
        self._db = db_path
        self._sync_lock = asyncio.Lock()
        self._init_error: AppError | None = None
        if db_path.exists():
            try:
                with closing(self._open(readonly=True)):
                    pass
            except (sqlite3.Error, OSError, ValueError, struct.error) as exc:
                self._init_error = _storage(str(exc))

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
            connection.execute("PRAGMA busy_timeout = 5000")
            if readonly:
                _require_supported_version(connection)
            else:
                with suppress(sqlite3.OperationalError):
                    connection.execute("PRAGMA journal_mode = WAL")
                self._initialize(connection)
        except BaseException:
            connection.close()
            raise
        return connection

    def _initialize(self, connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = connection.execute(
                "SELECT (SELECT user_version FROM pragma_user_version), "
                "(SELECT COUNT(*) FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%')"
            ).fetchone()
            version = int(row[0])
            _check_version(version, int(row[1]))
            if version != CURRENT_INDEX_SCHEMA_VERSION:
                for statement in _SCHEMA_STATEMENTS:
                    connection.execute(statement)
                connection.execute(
                    f"PRAGMA user_version = {CURRENT_INDEX_SCHEMA_VERSION}"
                )
            connection.commit()
        except BaseException:
            with suppress(sqlite3.Error):
                connection.execute("ROLLBACK")
            raise

    def _read[T](
        self, operation: Callable[[sqlite3.Connection], T], *, empty: T
    ) -> Result[T, AppError]:
        if self._init_error is not None:
            return Err(self._init_error)
        if not self._db.exists():
            return Ok(empty)
        try:
            with closing(self._open(readonly=True)) as connection:
                return Ok(operation(connection))
        except (sqlite3.Error, OSError, ValueError, struct.error) as exc:
            return Err(_storage(str(exc)))

    def _cached_vectors(
        self, connection: sqlite3.Connection, model: str
    ) -> tuple[tuple[str, tuple[float, ...]], ...]:
        rows = connection.execute(
            "SELECT c.chunk_sha256 AS sha256, e.dim AS dim, "
            "e.vector_blob AS vector_blob FROM memory_embeddings e "
            "JOIN memory_chunks c ON c.chunk_id = e.chunk_id WHERE e.model = ?",
            (model,),
        ).fetchall()
        return tuple(
            (
                str(row["sha256"]),
                _unpack(bytes(row["vector_blob"]), int(row["dim"])),
            )
            for row in rows
        )

    def _scan(
        self,
        connection: sqlite3.Connection,
        files: Sequence[tuple[str, Path, int, int]],
        model: str,
        tz: tzinfo,
    ) -> _Scan:
        existing = {
            str(row["rel_path"]): row
            for row in connection.execute(
                "SELECT rel_path, mtime_ns, size_bytes, sha256 FROM indexed_files"
            ).fetchall()
        }
        embedded_ids = {
            str(row["chunk_id"])
            for row in connection.execute(
                "SELECT chunk_id FROM memory_embeddings WHERE model = ?", (model,)
            ).fetchall()
        }
        cached = self._cached_vectors(connection, model)
        deleted = tuple(sorted(set(existing) - {rel_path for rel_path, *_ in files}))
        plans: list[_FilePlan] = []
        for rel_path, path, mtime_ns, size_bytes in files:
            indexed = existing.get(rel_path)
            chunk_ids = tuple(
                str(row["chunk_id"])
                for row in connection.execute(
                    "SELECT chunk_id FROM memory_chunks WHERE rel_path = ?",
                    (rel_path,),
                ).fetchall()
            )
            covered = not chunk_ids or all(
                chunk_id in embedded_ids for chunk_id in chunk_ids
            )
            if (
                indexed is not None
                and int(indexed["mtime_ns"]) == mtime_ns
                and int(indexed["size_bytes"]) == size_bytes
                and covered
            ):
                continue
            text = path.read_text(encoding="utf-8")
            sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if indexed is not None and str(indexed["sha256"]) == sha256 and covered:
                plans.append(
                    _FilePlan(
                        rel_path,
                        path,
                        memory_kind_for_path(rel_path),
                        mtime_ns,
                        size_bytes,
                        sha256,
                        (),
                        False,
                    )
                )
                continue
            chunks = chunk_markdown(rel_path, text, tz=tz)
            plans.append(
                _FilePlan(
                    rel_path,
                    path,
                    memory_kind_for_path(rel_path),
                    mtime_ns,
                    size_bytes,
                    sha256,
                    chunks,
                    True,
                )
            )
        return _Scan(deleted, tuple(plans), cached)

    def _delete_file(self, connection: sqlite3.Connection, rel_path: str) -> None:
        connection.execute(
            "DELETE FROM memory_chunks_fts WHERE chunk_id IN "
            "(SELECT chunk_id FROM memory_chunks WHERE rel_path = ?)",
            (rel_path,),
        )
        connection.execute("DELETE FROM memory_chunks WHERE rel_path = ?", (rel_path,))
        connection.execute("DELETE FROM indexed_files WHERE rel_path = ?", (rel_path,))

    def _insert_file(
        self,
        connection: sqlite3.Connection,
        plan: _FilePlan,
        vectors: Mapping[str, tuple[float, ...]],
        model: str,
        stamp: str,
    ) -> None:
        connection.execute(
            "INSERT OR REPLACE INTO indexed_files "
            "(rel_path, kind, mtime_ns, size_bytes, sha256, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                plan.rel_path,
                plan.kind.value,
                plan.mtime_ns,
                plan.size_bytes,
                plan.sha256,
                stamp,
            ),
        )
        for chunk in plan.chunks:
            vector = vectors[chunk.chunk_sha256]
            connection.execute(
                "INSERT INTO memory_chunks "
                "(chunk_id, chunk_key, rel_path, kind, heading, start_line, "
                "end_line, content, tags_json, occurred_at, importance, "
                "chunk_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunk.chunk_key,
                    chunk.rel_path,
                    chunk.kind.value,
                    chunk.heading,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.content,
                    json.dumps(list(chunk.tags), ensure_ascii=False),
                    None
                    if chunk.occurred_at is None
                    else chunk.occurred_at.isoformat(),
                    chunk.importance,
                    chunk.chunk_sha256,
                ),
            )
            connection.execute(
                "INSERT INTO memory_chunks_fts (chunk_id, rel_path, heading, content) "
                "VALUES (?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunk.rel_path,
                    chunk.heading,
                    chunk.content,
                ),
            )
            connection.execute(
                "INSERT INTO memory_embeddings (chunk_id, model, dim, vector_blob) "
                "VALUES (?, ?, ?, ?)",
                (chunk.chunk_id, model, len(vector), _pack(vector)),
            )

    def _apply(
        self,
        connection: sqlite3.Connection,
        scan: _Scan,
        vectors: Mapping[str, tuple[float, ...]],
        *,
        model: str,
        embedded_chunks: int,
        now: datetime,
    ) -> IndexSyncStats:
        stamp = now.astimezone(UTC).isoformat(timespec="microseconds")
        for rel_path in scan.deleted:
            self._delete_file(connection, rel_path)
        for plan in scan.files:
            if plan.rewrite:
                self._delete_file(connection, plan.rel_path)
                self._insert_file(connection, plan, vectors, model, stamp)
            else:
                connection.execute(
                    "UPDATE indexed_files SET mtime_ns = ?, size_bytes = ?, "
                    "indexed_at = ? WHERE rel_path = ?",
                    (plan.mtime_ns, plan.size_bytes, stamp, plan.rel_path),
                )
        files_count = int(
            connection.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]
        )
        chunks_count = int(
            connection.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[0]
        )
        return IndexSyncStats(files_count, chunks_count, embedded_chunks)

    def _refresh_scan(
        self, scan: _Scan, files: Sequence[tuple[str, Path, int, int]]
    ) -> _Scan:
        current = {
            rel_path: (path, mtime_ns, size_bytes)
            for rel_path, path, mtime_ns, size_bytes in files
        }
        fresh: list[_FilePlan] = []
        for plan in scan.files:
            info = current.get(plan.rel_path)
            if info is None:
                continue
            path, mtime_ns, size_bytes = info
            if mtime_ns != plan.mtime_ns or size_bytes != plan.size_bytes:
                continue
            if plan.rewrite:
                text = path.read_text(encoding="utf-8")
                if hashlib.sha256(text.encode("utf-8")).hexdigest() != plan.sha256:
                    continue
            fresh.append(plan)
        deleted = tuple(
            rel_path for rel_path in scan.deleted if rel_path not in current
        )
        return _Scan(deleted, tuple(fresh), scan.cached)

    async def sync(
        self,
        workspace: MemoryWorkspace,
        embeddings: EmbeddingProvider,
        *,
        tz: tzinfo,
        now: datetime,
    ) -> Result[IndexSyncStats, AppError]:
        async with self._sync_lock:
            return await self._sync(workspace, embeddings, tz=tz, now=now)

    async def _sync(
        self,
        workspace: MemoryWorkspace,
        embeddings: EmbeddingProvider,
        *,
        tz: tzinfo,
        now: datetime,
    ) -> Result[IndexSyncStats, AppError]:
        if self._init_error is not None:
            return Err(self._init_error)
        listed = workspace.iter_markdown_files()
        if is_err(listed):
            return Err(listed.error)
        try:
            with closing(self._open(readonly=False)) as connection, connection:
                scan = self._scan(connection, listed.value, embeddings.model, tz)
                vectors = dict(scan.cached)
                pending: dict[str, MemoryChunk] = {}
                for plan in scan.files:
                    if not plan.rewrite:
                        continue
                    for chunk in plan.chunks:
                        if chunk.chunk_sha256 not in vectors:
                            pending.setdefault(chunk.chunk_sha256, chunk)
                if pending:
                    embedded = await embeddings.embed(
                        tuple(chunk.content for chunk in pending.values())
                    )
                    if is_err(embedded):
                        return Err(embedded.error)
                    if len(embedded.value) != len(pending):
                        return Err(
                            _llm(
                                "Embedding provider returned a mismatched vector "
                                "count during index sync."
                            )
                        )
                    for chunk, vector in zip(
                        pending.values(), embedded.value, strict=True
                    ):
                        vectors[chunk.chunk_sha256] = vector
                refreshed = workspace.iter_markdown_files()
                if is_err(refreshed):
                    return Err(refreshed.error)
                stable_scan = self._refresh_scan(scan, refreshed.value)
                return Ok(
                    self._apply(
                        connection,
                        stable_scan,
                        vectors,
                        model=embeddings.model,
                        embedded_chunks=len(pending),
                        now=now,
                    )
                )
        except (sqlite3.Error, OSError, ValueError, struct.error) as exc:
            return Err(_storage(str(exc)))

    async def rebuild(
        self,
        workspace: MemoryWorkspace,
        embeddings: EmbeddingProvider,
        *,
        tz: tzinfo,
        now: datetime,
    ) -> Result[IndexSyncStats, AppError]:
        async with self._sync_lock:
            try:
                for suffix in ("", "-wal", "-shm"):
                    self._db.with_name(f"{self._db.name}{suffix}").unlink(
                        missing_ok=True
                    )
            except OSError as exc:
                return Err(_storage(str(exc)))
            self._init_error = None
            return await self._sync(workspace, embeddings, tz=tz, now=now)

    def _load_candidates(
        self,
        connection: sqlite3.Connection,
        query: str,
        model: str,
        kind: MemoryKind | None,
    ) -> _Candidates:
        match = _fts_match(query)
        if match is None:
            fts_ids: tuple[str, ...] = ()
        else:
            rows = connection.execute(
                "SELECT chunk_id FROM memory_chunks_fts WHERE "
                "memory_chunks_fts MATCH ? ORDER BY bm25(memory_chunks_fts)",
                (match,),
            ).fetchall()
            fts_ids = tuple(str(row["chunk_id"]) for row in rows)
        if kind is None:
            chunk_rows = connection.execute("SELECT * FROM memory_chunks").fetchall()
            vector_rows = connection.execute(
                "SELECT chunk_id, dim, vector_blob FROM memory_embeddings "
                "WHERE model = ?",
                (model,),
            ).fetchall()
        else:
            chunk_rows = connection.execute(
                "SELECT * FROM memory_chunks WHERE kind = ?", (kind.value,)
            ).fetchall()
            vector_rows = connection.execute(
                "SELECT e.chunk_id AS chunk_id, e.dim AS dim, "
                "e.vector_blob AS vector_blob FROM memory_embeddings e "
                "JOIN memory_chunks c ON c.chunk_id = e.chunk_id "
                "WHERE e.model = ? AND c.kind = ?",
                (model, kind.value),
            ).fetchall()
        return _Candidates(
            fts_ids,
            tuple(_chunk(row) for row in chunk_rows),
            tuple(
                (
                    str(row["chunk_id"]),
                    _unpack(bytes(row["vector_blob"]), int(row["dim"])),
                )
                for row in vector_rows
            ),
        )

    async def search_hybrid(
        self,
        query: str,
        embeddings: EmbeddingProvider,
        access_stats: Mapping[str, MemoryAccessStat],
        *,
        now: datetime,
        token_budget: int,
        kind: MemoryKind | None = None,
        limit: int | None = None,
        exclude_standing: bool = True,
    ) -> Result[tuple[RankedMemory, ...], AppError]:
        if not query.strip():
            return Err(_validation("Search query is empty."))
        embedded = await embeddings.embed((query,))
        if is_err(embedded):
            return Err(embedded.error)
        if len(embedded.value) != 1:
            return Err(
                _llm("Embedding provider did not return exactly one query vector.")
            )
        vector = embedded.value[0]
        loaded = self._read(
            lambda connection: self._load_candidates(
                connection, query, embeddings.model, kind
            ),
            empty=_EMPTY_CANDIDATES,
        )
        if is_err(loaded):
            return Err(loaded.error)
        for _chunk_id, candidate in loaded.value.vectors:
            if len(candidate) != len(vector):
                return Err(
                    _storage(
                        "Stored embedding dimension does not match the query embedding."
                    )
                )
        chunks_by_id = {chunk.chunk_id: chunk for chunk in loaded.value.chunks}
        scores = tuple(
            (chunk_id, cosine_similarity(vector, candidate))
            for chunk_id, candidate in loaded.value.vectors
        )
        ranked = rank_and_pack_memories(
            loaded.value.fts_ids,
            scores,
            chunks_by_id,
            access_stats,
            now=now,
            token_budget=token_budget,
            estimate_tokens=estimate_tokens,
            exclude_standing=exclude_standing,
        )
        if limit is None:
            return Ok(ranked)
        return Ok(ranked[:limit])

    def stats(self) -> Result[tuple[int, int], AppError]:
        def count(connection: sqlite3.Connection) -> tuple[int, int]:
            return (
                int(
                    connection.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[
                        0
                    ]
                ),
                int(
                    connection.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[
                        0
                    ]
                ),
            )

        return self._read(count, empty=(0, 0))
