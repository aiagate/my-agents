import asyncio
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from flow_res import Err, Ok, Result

from my_agents.core.context import AssembledContext
from my_agents.core.types import (
    AppError,
    AppErrorKind,
    ChatMessage,
    CompactionOutput,
    CompactionState,
    ConversationCounts,
    ConversationState,
    CoreDemotion,
    CoreMemoryOp,
    DailyExtractionItem,
    EventAction,
    EventDecision,
    EventEnvelope,
    EventRecord,
    EventStatus,
    IndexSyncStats,
    MemoryAccessStat,
    MemoryAuditOp,
    MemoryAuditRecord,
    MemoryBlock,
    MemoryExtractionPlan,
    MemoryKind,
    MemoryProvenance,
    MessageOrigin,
    NoteUpdateOp,
    ProactiveNotice,
    ProactivePolicy,
    RankedMemory,
    SecretStr,
    StandingMemory,
    TimelineItem,
    TimelineKind,
    UserMemoryOp,
)
from my_agents.shell.embeddings import EmbeddingProvider
from my_agents.shell.engine import CharacterEngine, ProactiveChannel
from my_agents.shell.llm import ChatReply, ChatToolbox
from my_agents.shell.logger import IAppLogger, LogEntry
from my_agents.shell.memory_index import MemoryIndex
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.settings import Settings, load_settings
from my_agents.shell.store import (
    EventCommit,
    MemoryBatch,
    MemoryBatchAudit,
    MemoryBatchFile,
    MessageEntry,
    PendingEvent,
    Store,
)
from tests.helpers import assert_err

_SUBSCRIBERS_NAME = "_subscribers"
_POST_TURN_TASKS_NAME = "_post_turn_tasks"


@dataclass
class _SpyLogger(IAppLogger):
    entries: list[LogEntry] = field(default_factory=list)

    def log(self, entry: LogEntry) -> None:
        self.entries.append(entry)

    def close(self) -> None:
        return None


class _FakeEmbeddings:
    def __init__(self, error: AppError | None = None) -> None:
        self.error = error
        self.closed = False

    @property
    def model(self) -> str:
        return "fake-embed"

    async def embed(
        self, texts: Sequence[str]
    ) -> Result[tuple[tuple[float, ...], ...], AppError]:
        if self.error is not None:
            return Err(self.error)
        return Ok(tuple((float(len(text)), 1.0) for text in texts))

    async def aclose(self) -> None:
        self.closed = True


class _StubIndex(MemoryIndex):
    def __init__(
        self,
        db_path: Path,
        *,
        hits: Sequence[RankedMemory] = (),
        sync_error: AppError | None = None,
        search_error: AppError | None = None,
        rebuild_error: AppError | None = None,
        stats_error: AppError | None = None,
    ) -> None:
        super().__init__(db_path)
        self.hits = tuple(hits)
        self.sync_error = sync_error
        self.sync_fail_at: int | None = None
        self.search_error = search_error
        self.rebuild_error = rebuild_error
        self.stats_error = stats_error
        self.sync_calls = 0
        self.search_calls = 0
        self.rebuild_calls = 0

    async def sync(
        self,
        workspace: MemoryWorkspace,
        embeddings: EmbeddingProvider,
        *,
        tz,
        now: datetime,
    ) -> Result[IndexSyncStats, AppError]:
        del workspace, embeddings, tz, now
        self.sync_calls += 1
        if self.sync_error is not None:
            return Err(self.sync_error)
        if self.sync_fail_at == self.sync_calls:
            return Err(AppError(AppErrorKind.LLM, "sync failed"))
        return Ok(IndexSyncStats(3, 7, 1))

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
        del query, embeddings, access_stats, now, token_budget, kind, limit
        del exclude_standing
        self.search_calls += 1
        if self.search_error is not None:
            return Err(self.search_error)
        return Ok(self.hits)

    async def rebuild(
        self,
        workspace: MemoryWorkspace,
        embeddings: EmbeddingProvider,
        *,
        tz,
        now: datetime,
    ) -> Result[IndexSyncStats, AppError]:
        del workspace, embeddings, tz, now
        self.rebuild_calls += 1
        if self.rebuild_error is not None:
            return Err(self.rebuild_error)
        return Ok(IndexSyncStats(4, 9, 9))

    def stats(self) -> Result[tuple[int, int], AppError]:
        if self.stats_error is not None:
            return Err(self.stats_error)
        return Ok((3, 7))


class _FaultStore(Store):
    def __init__(
        self,
        db_path: Path,
        *,
        failures: dict[str, AppError] | None = None,
    ) -> None:
        super().__init__(db_path)
        self.failures: dict[str, AppError] = dict(failures or {})
        self.fail_on: dict[str, set[int]] = {}
        self.call_counts: dict[str, int] = {}
        self.reset_after_save = False

    def _failure(self, name: str) -> AppError | None:
        count = self.call_counts.get(name, 0) + 1
        self.call_counts[name] = count
        if count in self.fail_on.get(name, set()):
            return AppError(AppErrorKind.STORAGE, f"{name} failed at {count}")
        return self.failures.get(name)

    def get_compaction(
        self, conversation_id: str
    ) -> Result[CompactionState | None, AppError]:
        failure = self._failure("get_compaction")
        if failure is not None:
            return Err(failure)
        return super().get_compaction(conversation_id)

    def uncompacted_messages(
        self, conversation_id: str, *, after_message_id: str | None = None
    ) -> Result[tuple[ChatMessage, ...], AppError]:
        failure = self._failure("uncompacted_messages")
        if failure is not None:
            return Err(failure)
        return super().uncompacted_messages(
            conversation_id, after_message_id=after_message_id
        )

    def get_state(self, conversation_id: str) -> Result[ConversationState, AppError]:
        failure = self._failure("get_state")
        if failure is not None:
            return Err(failure)
        return super().get_state(conversation_id)

    def list_pending_notes(
        self, conversation_id: str, *, limit: int = 5
    ) -> Result[tuple[tuple[EventRecord, ...], int], AppError]:
        failure = self._failure("list_pending_notes")
        if failure is not None:
            return Err(failure)
        return super().list_pending_notes(conversation_id, limit=limit)

    def list_memory_access_stats(
        self,
    ) -> Result[dict[str, MemoryAccessStat], AppError]:
        failure = self._failure("list_memory_access_stats")
        if failure is not None:
            return Err(failure)
        return super().list_memory_access_stats()

    def bump_epoch(
        self, conversation_id: str, now: datetime
    ) -> Result[ConversationState, AppError]:
        failure = self._failure("bump_epoch")
        if failure is not None:
            return Err(failure)
        return super().bump_epoch(conversation_id, now)

    def commit_turn(
        self,
        conversation_id: str,
        entries: Sequence[MessageEntry],
        *,
        surfaced_event_ids: Sequence[str] = (),
        recalled_chunk_keys: Sequence[str] = (),
        now: datetime,
        memory_request_id: str | None = None,
        assistant_trusted: bool = True,
    ) -> Result[tuple[ChatMessage, ...], AppError]:
        failure = self._failure("commit_turn")
        if failure is not None:
            return Err(failure)
        return super().commit_turn(
            conversation_id,
            entries,
            surfaced_event_ids=surfaced_event_ids,
            recalled_chunk_keys=recalled_chunk_keys,
            now=now,
            memory_request_id=memory_request_id,
            assistant_trusted=assistant_trusted,
        )

    def append_messages(
        self,
        conversation_id: str,
        entries: Sequence[MessageEntry],
        now: datetime,
        *,
        reserve_memory: bool = False,
    ) -> Result[tuple[ChatMessage, ...], AppError]:
        failure = self._failure("append_messages")
        if failure is not None:
            return Err(failure)
        return super().append_messages(
            conversation_id, entries, now, reserve_memory=reserve_memory
        )

    def release_memory_request(self, request_id: str):
        failure = self._failure("release_memory_request")
        if failure is not None:
            return Err(failure)
        return super().release_memory_request(request_id)

    def promote_reserved_memory_requests(self):
        failure = self._failure("promote_reserved_memory_requests")
        if failure is not None:
            return Err(failure)
        return super().promote_reserved_memory_requests()

    def list_received_events(self) -> Result[tuple[PendingEvent, ...], AppError]:
        failure = self._failure("list_received_events")
        if failure is not None:
            return Err(failure)
        return super().list_received_events()

    def append_memory_audit(
        self, records: Sequence[MemoryAuditRecord]
    ) -> Result[None, AppError]:
        failure = self._failure("append_memory_audit")
        if failure is not None:
            return Err(failure)
        return super().append_memory_audit(records)

    def save_compaction(
        self,
        state: CompactionState,
        *,
        expected: CompactionState | None,
        expected_epoch: int,
    ) -> Result[None, AppError]:
        failure = self._failure("save_compaction")
        if failure is not None:
            return Err(failure)
        result = super().save_compaction(
            state, expected=expected, expected_epoch=expected_epoch
        )
        if self.reset_after_save and isinstance(result, Ok):
            self.reset_after_save = False
            self.reset_conversation(state.conversation_id)
        return result

    def ensure_conversation(
        self, conversation_id: str, now: datetime
    ) -> Result[ConversationState, AppError]:
        failure = self._failure("ensure_conversation")
        if failure is not None:
            return Err(failure)
        return super().ensure_conversation(conversation_id, now)

    def insert_event(self, record: EventRecord) -> Result[EventRecord, AppError]:
        failure = self._failure("insert_event")
        if failure is not None:
            return Err(failure)
        return super().insert_event(record)

    def finalize_event(
        self,
        conversation_id: str,
        event_id: str,
        decision: EventDecision,
        *,
        received_epoch: int,
        now: datetime,
        policy: ProactivePolicy,
    ) -> Result[EventCommit, AppError]:
        failure = self._failure("finalize_event")
        if failure is not None:
            return Err(failure)
        return super().finalize_event(
            conversation_id,
            event_id,
            decision,
            received_epoch=received_epoch,
            now=now,
            policy=policy,
        )

    def fail_event(
        self, conversation_id: str, event_id: str, failure_reason: str
    ) -> Result[EventRecord, AppError]:
        failure = self._failure("fail_event")
        if failure is not None:
            return Err(failure)
        return super().fail_event(conversation_id, event_id, failure_reason)

    def list_timeline(
        self,
        conversation_id: str,
        *,
        limit: int = 50,
        after_id: str | None = None,
    ) -> Result[tuple[TimelineItem, ...], AppError]:
        failure = self._failure("list_timeline")
        if failure is not None:
            return Err(failure)
        return super().list_timeline(conversation_id, limit=limit, after_id=after_id)

    def list_conversations(self, *, limit: int = 100) -> Result[tuple, AppError]:
        failure = self._failure("list_conversations")
        if failure is not None:
            return Err(failure)
        return super().list_conversations(limit=limit)

    def counts(self, conversation_id: str) -> Result[ConversationCounts, AppError]:
        failure = self._failure("counts")
        if failure is not None:
            return Err(failure)
        return super().counts(conversation_id)

    def list_memory_audit(
        self, *, limit: int = 50
    ) -> Result[tuple[MemoryAuditRecord, ...], AppError]:
        failure = self._failure("list_memory_audit")
        if failure is not None:
            return Err(failure)
        return super().list_memory_audit(limit=limit)

    def reset_conversation(self, conversation_id: str) -> Result[int, AppError]:
        failure = self._failure("reset_conversation")
        if failure is not None:
            return Err(failure)
        return super().reset_conversation(conversation_id)

    def get_message(self, message_id: str):
        failure = self._failure("get_message")
        if failure is not None:
            return Err(failure)
        return super().get_message(message_id)

    def list_pending_memory_requests(self):
        failure = self._failure("list_pending_memory_requests")
        if failure is not None:
            return Err(failure)
        return super().list_pending_memory_requests()

    def complete_memory_request(self, request_id: str, now: datetime):
        failure = self._failure("complete_memory_request")
        if failure is not None:
            return Err(failure)
        return super().complete_memory_request(request_id, now)

    def fail_memory_request(self, request_id: str, reason: str, now: datetime):
        failure = self._failure("fail_memory_request")
        if failure is not None:
            return Err(failure)
        return super().fail_memory_request(request_id, reason, now)

    def save_memory_batch(self, batch):
        failure = self._failure("save_memory_batch")
        if failure is not None:
            return Err(failure)
        return super().save_memory_batch(batch)

    def prepared_memory_batches(self, *, request_id=None):
        failure = self._failure("prepared_memory_batches")
        if failure is not None:
            return Err(failure)
        return super().prepared_memory_batches(request_id=request_id)

    def commit_memory_batch(self, batch, now: datetime):
        failure = self._failure("commit_memory_batch")
        if failure is not None:
            return Err(failure)
        return super().commit_memory_batch(batch, now)

    def save_context_request(self, request):
        failure = self._failure("save_context_request")
        if failure is not None:
            return Err(failure)
        return super().save_context_request(request)

    def get_context_request(self, conversation_id: str):
        failure = self._failure("get_context_request")
        if failure is not None:
            return Err(failure)
        return super().get_context_request(conversation_id)


class _FaultWorkspace(MemoryWorkspace):
    def __init__(
        self,
        root: Path,
        *,
        failures: dict[str, AppError] | None = None,
    ) -> None:
        super().__init__(root)
        self.failures: dict[str, AppError] = dict(failures or {})
        self.fail_on_read_standing: int | None = None
        self.read_standing_calls = 0
        self.read_optional_calls: list[str] = []
        self.write_calls = 0
        self.remove_calls = 0
        self.snapshot_calls = 0
        self.fail_write_at: int | None = None
        self.fail_snapshot_at: int | None = None
        self.fail_remove = False

    def ensure_initialized(self) -> Result[None, AppError]:
        failure = self.failures.get("ensure_initialized")
        if failure is not None:
            return Err(failure)
        return super().ensure_initialized()

    def read_standing(self) -> Result[StandingMemory, AppError]:
        self.read_standing_calls += 1
        failure = self.failures.get("read_standing")
        if failure is not None:
            return Err(failure)
        if self.fail_on_read_standing == self.read_standing_calls:
            return Err(AppError(AppErrorKind.STORAGE, "standing failed"))
        return super().read_standing()

    def list_files(
        self, prefix: str = ""
    ) -> Result[tuple[tuple[str, int, tuple[str, ...]], ...], AppError]:
        failure = self.failures.get("list_files")
        if failure is not None:
            return Err(failure)
        return super().list_files(prefix)

    def read_optional(self, rel_path: str) -> Result[str, AppError]:
        self.read_optional_calls.append(rel_path)
        failure = self.failures.get("read_optional")
        if failure is not None:
            return Err(failure)
        daily_failure = self.failures.get("read_daily")
        if daily_failure is not None and rel_path.startswith("daily/"):
            return Err(daily_failure)
        note_failure = self.failures.get("read_note")
        if note_failure is not None and rel_path.startswith("notes/"):
            return Err(note_failure)
        return super().read_optional(rel_path)

    def read_snapshot(self, rel_path: str) -> Result[tuple[bool, str], AppError]:
        self.snapshot_calls += 1
        if self.fail_snapshot_at == self.snapshot_calls:
            return Err(AppError(AppErrorKind.STORAGE, "snapshot failed"))
        failure = self.failures.get("read_optional")
        if failure is not None:
            return Err(failure)
        daily_failure = self.failures.get("read_daily")
        if daily_failure is not None and rel_path.startswith("daily/"):
            return Err(daily_failure)
        note_failure = self.failures.get("read_note")
        if note_failure is not None and rel_path.startswith("notes/"):
            return Err(note_failure)
        return super().read_snapshot(rel_path)

    def write_files_atomic(
        self, updates: Sequence[tuple[str, str]]
    ) -> Result[None, AppError]:
        self.write_calls += 1
        failure = self.failures.get("write_files_atomic")
        if failure is not None:
            return Err(failure)
        if self.fail_write_at == self.write_calls:
            return Err(AppError(AppErrorKind.STORAGE, "write failed"))
        return super().write_files_atomic(updates)

    def remove_files(self, rel_paths: Sequence[str]) -> Result[None, AppError]:
        self.remove_calls += 1
        if self.fail_remove:
            return Err(AppError(AppErrorKind.STORAGE, "remove failed"))
        return super().remove_files(rel_paths)


class _FakeLlm:
    def __init__(self) -> None:
        self.start_result: Result[None, AppError] = Ok(None)
        self.chat_result: Result[ChatReply, AppError] = Ok(ChatReply("reply text"))
        self.eval_result: Result[EventDecision, AppError] = Ok(
            EventDecision(
                action=EventAction.NOTE, message="", note="noted", reason="ambient"
            )
        )
        self.extract_result: Result[MemoryExtractionPlan, AppError] = Ok(
            MemoryExtractionPlan()
        )
        self.compact_result: Result[CompactionOutput, AppError] = Ok(
            CompactionOutput(summary="compacted summary")
        )
        self.chat_gate: asyncio.Event | None = None
        self.chat_started: asyncio.Event | None = None
        self.chat_gates: dict[str, asyncio.Event] = {}
        self.chat_started_by_text: dict[str, asyncio.Event] = {}
        self.eval_gate: asyncio.Event | None = None
        self.eval_started: asyncio.Event | None = None
        self.extract_gate: asyncio.Event | None = None
        self.extract_started: asyncio.Event | None = None
        self.extract_raises: Exception | None = None
        self.extract_queue: list[Result[MemoryExtractionPlan, AppError]] = []
        self.compact_gate: asyncio.Event | None = None
        self.compact_started: asyncio.Event | None = None
        self.compact_raises: Exception | None = None
        self.eval_error_raises: Exception | None = None
        self.chat_calls = 0
        self.extract_calls: list[dict[str, object]] = []
        self.compact_calls: list[dict[str, object]] = []
        self.last_context: AssembledContext | None = None
        self.last_eval: tuple[str, str] | None = None
        self.active_evals = 0
        self.max_active_evals = 0
        self.closed = False

    async def start(self) -> Result[None, AppError]:
        return self.start_result

    async def aclose(self) -> None:
        self.closed = True

    async def chat(
        self,
        conversation_id: str,
        user_text: str,
        context: AssembledContext,
    ) -> Result[ChatReply, AppError]:
        del conversation_id
        self.last_context = context
        self.chat_calls += 1
        if self.chat_started is not None:
            self.chat_started.set()
        started = self.chat_started_by_text.get(user_text)
        if started is not None:
            started.set()
        gate = self.chat_gates.get(user_text)
        if gate is not None:
            await gate.wait()
        if self.chat_gate is not None:
            await self.chat_gate.wait()
        return self.chat_result

    async def evaluate_event(
        self,
        envelope: EventEnvelope,
        stable_prefix: str,
        proactive_preferences_md: str,
    ) -> Result[EventDecision, AppError]:
        del envelope
        self.last_eval = (stable_prefix, proactive_preferences_md)
        self.active_evals += 1
        self.max_active_evals = max(self.max_active_evals, self.active_evals)
        try:
            if self.eval_started is not None:
                self.eval_started.set()
            if self.eval_gate is not None:
                await self.eval_gate.wait()
            if self.eval_error_raises is not None:
                raise self.eval_error_raises
            return self.eval_result
        finally:
            self.active_evals -= 1

    async def extract_memories(
        self,
        *,
        user_text: str,
        assistant_text: str | None,
        standing: StandingMemory,
        note_index: str,
        now: datetime,
        tz,
        conversation_id: str = "default",
    ) -> Result[MemoryExtractionPlan, AppError]:
        self.extract_calls.append(
            {
                "user_text": user_text,
                "assistant_text": assistant_text,
                "standing": standing,
                "note_index": note_index,
                "now": now,
                "tz": tz,
                "conversation_id": conversation_id,
            }
        )
        if self.extract_started is not None:
            self.extract_started.set()
        if self.extract_gate is not None:
            await self.extract_gate.wait()
        if self.extract_raises is not None:
            raise self.extract_raises
        if self.extract_queue:
            return self.extract_queue.pop(0)
        return self.extract_result

    async def compact_history(
        self,
        *,
        previous_summary: str,
        messages: Sequence[ChatMessage],
        conversation_id: str = "default",
    ) -> Result[CompactionOutput, AppError]:
        self.compact_calls.append(
            {
                "previous_summary": previous_summary,
                "messages": tuple(messages),
                "conversation_id": conversation_id,
            }
        )
        if self.compact_started is not None:
            self.compact_started.set()
        if self.compact_gate is not None:
            await self.compact_gate.wait()
        if self.compact_raises is not None:
            raise self.compact_raises
        return self.compact_result


class _FakeDeliverer:
    def __init__(self, public: str | None = "test-public-key") -> None:
        self._public = public
        self.notices: list[ProactiveNotice] = []
        self.closed = False
        self.failure: Exception | None = None

    @property
    def public_key(self) -> str | None:
        return self._public

    async def deliver(self, notice: ProactiveNotice) -> None:
        self.notices.append(notice)
        if self.failure is not None:
            raise self.failure

    async def aclose(self) -> None:
        self.closed = True


def _settings(tmp_path: Path, **overrides: str) -> Settings:
    loaded = load_settings(
        env={
            "DATA_DIR": str(tmp_path),
            "PROACTIVE_QUIET_HOURS_START": "0",
            "PROACTIVE_QUIET_HOURS_END": "0",
            "PROACTIVE_USER_ACTIVE_MINUTES": "0",
            **overrides,
        }
    )
    assert isinstance(loaded, Ok)
    return loaded.value


def _chunk(
    chunk_id: str = "chunk-1",
    *,
    rel_path: str = "notes/a.md",
    content: str = "alpha content",
) -> RankedMemory:
    from my_agents.core.types import MemoryChunk

    return RankedMemory(
        chunk=MemoryChunk(
            chunk_id=chunk_id,
            chunk_key=f"{rel_path}#L1-L1",
            rel_path=rel_path,
            kind=MemoryKind.NOTE,
            heading="Alpha",
            start_line=1,
            end_line=1,
            content=content,
            tags=("alpha",),
            occurred_at=None,
            importance=0.5,
            chunk_sha256="sha",
        ),
        score=0.5,
    )


def _make_engine(
    tmp_path: Path,
    *,
    deliverer: ProactiveChannel | None = None,
    redactions: Sequence[SecretStr] = (),
    workspace_class: type[MemoryWorkspace] = MemoryWorkspace,
    workspace: MemoryWorkspace | None = None,
    store_class: type[Store] = _FaultStore,
    store: _FaultStore | None = None,
    index: _StubIndex | None = None,
    embeddings: _FakeEmbeddings | None = None,
    **overrides: str,
) -> tuple[CharacterEngine, _FaultStore, _FakeLlm, _SpyLogger, _StubIndex]:
    settings = _settings(tmp_path, **overrides)
    resolved_store = store or store_class(settings.db_path)
    assert isinstance(resolved_store, _FaultStore)
    resolved_workspace = workspace or workspace_class(settings.memory_dir)
    resolved_index = index or _StubIndex(tmp_path / "memory_index.db")
    resolved_embeddings = embeddings or _FakeEmbeddings()
    llm = _FakeLlm()
    logger = _SpyLogger()
    clock_state = [datetime(2026, 5, 1, 10, 0, tzinfo=UTC)]

    def clock() -> datetime:
        current = clock_state[0]
        clock_state[0] = current + timedelta(seconds=1)
        return current

    engine = CharacterEngine(
        resolved_store,
        resolved_workspace,
        resolved_index,
        resolved_embeddings,
        llm,
        settings,
        logger,
        clock=clock,
        proactive_channel=deliverer,
        redactions=redactions,
    )
    return engine, resolved_store, llm, logger, resolved_index


async def _wait_for(predicate, *, limit: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met before timeout")


async def _wait_memory_settled(store: Store) -> None:
    def settled() -> bool:
        requests = store.list_pending_memory_requests()
        return isinstance(requests, Ok) and not requests.value

    await _wait_for(settled)


async def _wait_settled(store: Store, *event_ids: str) -> None:
    for event_id in event_ids:
        await _wait_for(lambda event_id=event_id: _event_settled(store, event_id))


def _event_settled(store: Store, event_id: str) -> bool:
    loaded = store.get_event(event_id)
    return (
        isinstance(loaded, Ok)
        and loaded.value is not None
        and loaded.value.status is not EventStatus.RECEIVED
    )


def _audit_count(store: Store) -> int:
    audits = store.list_memory_audit(limit=50)
    return len(audits.value) if isinstance(audits, Ok) else 0


def _compaction_summary(store: Store) -> str:
    compacted = store.get_compaction("default")
    if not isinstance(compacted, Ok) or compacted.value is None:
        return ""
    return compacted.value.summary_text


def _compaction_count(store: Store) -> int:
    compacted = store.get_compaction("default")
    if not isinstance(compacted, Ok) or compacted.value is None:
        return 0
    return compacted.value.compacted_message_count


def _compaction_exists(store: Store) -> bool:
    compacted = store.get_compaction("default")
    return isinstance(compacted, Ok) and compacted.value is not None


def _note_record(event_id: str, minutes: int, *, conversation_id: str = "default"):
    when = datetime(2026, 5, 1, 10, 0, tzinfo=UTC) + timedelta(minutes=minutes)
    return EventRecord(
        event_id=event_id,
        conversation_id=conversation_id,
        idempotency_key=event_id,
        name="email.received",
        source="mail",
        occurred_at=when,
        received_at=when,
        status=EventStatus.COMPLETED,
        action=EventAction.NOTE,
        reason="ambient",
        note=f"note {minutes}",
        payload_json="{}",
        failure_reason="",
        surfaced_at=None,
    )


@pytest.mark.anyio
async def test_engine_start_snapshots_reindex_and_audit(tmp_path: Path) -> None:
    hits = (_chunk(),)
    engine, store, llm, logger, index = _make_engine(
        tmp_path, index=_StubIndex(tmp_path / "memory_index.db", hits=hits)
    )
    assert isinstance(await engine.start(), Ok)
    assert engine.logger is logger
    assert index.sync_calls == 1

    snapshot = engine.get_memory_snapshot()
    assert isinstance(snapshot, Ok)
    assert snapshot.value.soul_name == "Sora"
    assert snapshot.value.core_chars > 0
    assert snapshot.value.core_max_chars == 4096
    assert (snapshot.value.indexed_files, snapshot.value.indexed_chunks) == (3, 7)
    assert snapshot.value.embedding_model == "fake-embed"

    rebuilt = await engine.reindex_memory()
    assert isinstance(rebuilt, Ok)
    assert rebuilt.value == IndexSyncStats(4, 9, 9)
    assert index.rebuild_calls == 1

    audits = engine.list_memory_audit()
    assert audits == Ok(())
    assert engine.list_memory_audit(limit=0) == Ok(())

    index.stats_error = AppError(AppErrorKind.STORAGE, "stats failed")
    assert_err(
        engine.get_memory_snapshot(),
        kind=AppErrorKind.STORAGE,
        message_contains="stats failed",
    )
    index.stats_error = None
    index.rebuild_error = AppError(AppErrorKind.LLM, "rebuild failed")
    assert_err(
        await engine.reindex_memory(),
        kind=AppErrorKind.LLM,
        message_contains="rebuild failed",
    )
    index.rebuild_error = None

    store.failures["list_memory_audit"] = AppError(AppErrorKind.STORAGE, "audit failed")
    assert_err(
        engine.list_memory_audit(), kind=AppErrorKind.STORAGE, message_contains="audit"
    )
    store.failures.clear()

    await engine.aclose()
    assert llm.closed is True


@pytest.mark.anyio
async def test_engine_start_failure_paths(tmp_path: Path) -> None:
    missing = _FaultWorkspace(
        tmp_path / "missing" / "memory",
        failures={"ensure_initialized": AppError(AppErrorKind.STORAGE, "init failed")},
    )
    engine, _store, llm, _logger, _index = _make_engine(
        tmp_path / "init", workspace=missing
    )
    assert_err(
        await engine.start(), kind=AppErrorKind.STORAGE, message_contains="init failed"
    )
    assert llm.closed is False

    broken_soul = _FaultWorkspace(
        tmp_path / "soul" / "memory",
        failures={"read_standing": AppError(AppErrorKind.VALIDATION, "soul failed")},
    )
    soul_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "soul", workspace=broken_soul
    )
    assert_err(
        await soul_engine.start(),
        kind=AppErrorKind.VALIDATION,
        message_contains="soul failed",
    )

    sync_engine, _store, _llm, _logger, sync_index = _make_engine(
        tmp_path / "sync", workspace_class=MemoryWorkspace
    )
    sync_index.sync_error = AppError(AppErrorKind.LLM, "sync failed")
    assert_err(
        await sync_engine.start(), kind=AppErrorKind.LLM, message_contains="sync failed"
    )

    start_engine, _store, start_llm, _logger, _index = _make_engine(
        tmp_path / "start", workspace_class=MemoryWorkspace
    )
    start_llm.start_result = Err(AppError(AppErrorKind.LLM, "start failed"))
    assert_err(
        await start_engine.start(),
        kind=AppErrorKind.LLM,
        message_contains="start failed",
    )

    recover_store = _FaultStore(
        tmp_path / "recover" / "state.db",
        failures={
            "list_received_events": AppError(
                AppErrorKind.STORAGE, "receive recovery failed"
            )
        },
    )
    recover_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "recover", store=recover_store
    )
    assert_err(
        await recover_engine.start(),
        kind=AppErrorKind.STORAGE,
        message_contains="receive recovery failed",
    )

    snapshot_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "snap",
        workspace=_FaultWorkspace(
            tmp_path / "snap" / "memory",
            failures={"read_standing": AppError(AppErrorKind.STORAGE, "stand failed")},
        ),
    )
    assert_err(
        snapshot_engine.get_memory_snapshot(),
        kind=AppErrorKind.STORAGE,
        message_contains="stand failed",
    )


@pytest.mark.anyio
async def test_engine_submit_message_and_post_turn_memory(tmp_path: Path) -> None:
    hits = (_chunk(), _chunk("chunk-2", rel_path="daily/2026-05-01.md"))
    engine, store, llm, logger, index = _make_engine(
        tmp_path, index=_StubIndex(tmp_path / "memory_index.db", hits=hits)
    )
    assert isinstance(await engine.start(), Ok)

    first = await engine.submit_message("default", "  こんにちは  ")
    assert isinstance(first, Ok)
    await _wait_memory_settled(store)
    assert first.value.reply == "reply text"
    assert first.value.recalled_chunk_ids == ("chunk-1", "chunk-2")
    assert llm.last_context is not None
    assert llm.last_context.pending_event_count == 0
    await _wait_for(lambda: llm.extract_calls)
    assert llm.extract_calls[0]["user_text"] == "こんにちは"
    assert llm.extract_calls[0]["assistant_text"] == "reply text"
    assert isinstance(llm.extract_calls[0]["standing"], StandingMemory)

    root = tmp_path / "memory"
    (root / "MEMORY.md").write_text(
        "# MEMORY\n\n## Facts\n\n- old fact\n\n## Preferences\n\n## Commitments\n",
        encoding="utf-8",
    )
    plan = MemoryExtractionPlan(
        demotions=(
            CoreDemotion(
                block=MemoryBlock.FACTS, old_text="- old fact", reason="stale"
            ),
        ),
        core_ops=(
            CoreMemoryOp(
                action="append",
                block=MemoryBlock.PREFERENCES,
                content="- likes matcha",
                reason="told me",
            ),
        ),
        user_ops=(
            UserMemoryOp(action="append", content="- lives in Tokyo", reason="told me"),
        ),
        daily_entries=(
            DailyExtractionItem(
                summary="met at a cafe", tags=("work",), importance=0.7
            ),
        ),
        note_ops=(
            NoteUpdateOp(
                slug="work",
                heading="Projects",
                action="append",
                content="- alpha",
                reason="r1",
            ),
            NoteUpdateOp(
                slug="work",
                heading="Projects",
                action="replace",
                old_text="- alpha",
                content="- beta",
                reason="r2",
            ),
            NoteUpdateOp(
                slug="work",
                heading="Projects",
                action="rewrite",
                content="- gamma",
                reason="r3",
            ),
            NoteUpdateOp(
                slug="work",
                heading="Projects",
                action="delete",
                old_text="- gamma",
                reason="r4",
            ),
        ),
    )
    llm.extract_result = Ok(plan)
    second = await engine.submit_message("default", "抹茶と東京の話")
    assert isinstance(second, Ok)
    await _wait_for(
        lambda: "likes matcha" in (root / "MEMORY.md").read_text(encoding="utf-8")
    )
    await _wait_for(
        lambda: "lives in Tokyo" in (root / "USER.md").read_text(encoding="utf-8")
    )
    await _wait_for(lambda: (root / "notes" / "work.md").exists())
    await _wait_for(
        lambda: (
            "met at a cafe"
            in (root / "daily" / "2026-05-01.md").read_text(encoding="utf-8")
        )
    )
    daily = (root / "daily" / "2026-05-01.md").read_text(encoding="utf-8")
    assert "Core Memory 降格" in daily
    assert "\n\n## " in daily

    await _wait_for(lambda: _audit_count(store) >= 8)
    audits = store.list_memory_audit(limit=50)
    assert isinstance(audits, Ok)
    ops = {record.op for record in audits.value}
    assert {
        MemoryAuditOp.DEMOTE,
        MemoryAuditOp.APPEND,
        MemoryAuditOp.REPLACE,
        MemoryAuditOp.REWRITE,
        MemoryAuditOp.DELETE,
    } <= ops
    assert all(record.source_turn_id for record in audits.value)
    assert all(
        record.provenance is MemoryProvenance.USER_TURN for record in audits.value
    )
    assert index.sync_calls >= 2


@pytest.mark.anyio
async def test_engine_post_turn_extractor_tainted_turn_is_user_only(
    tmp_path: Path,
) -> None:
    engine, store, llm, logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    for index in range(2):
        assert isinstance(store.insert_event(_note_record(f"evt_{index}", index)), Ok)
    llm.extract_result = Ok(
        MemoryExtractionPlan(
            daily_entries=(DailyExtractionItem(summary="trusted fact"),)
        )
    )
    outcome = await engine.submit_message("default", "信頼できる発話")
    assert isinstance(outcome, Ok)
    assert outcome.value.surfaced_event_ids
    await _wait_for(lambda: llm.extract_calls)
    call = llm.extract_calls[0]
    assert call["assistant_text"] is None
    assert "event" not in str(call["user_text"]).lower()
    assert "外部イベント" not in str(call["user_text"])
    assert "note 1" not in str(call["user_text"])
    daily_files = list((tmp_path / "memory" / "daily").glob("*.md"))
    assert daily_files
    assert "trusted fact" in daily_files[0].read_text(encoding="utf-8")
    assert logger.entries == []


@pytest.mark.anyio
async def test_engine_post_turn_failures_are_logged(tmp_path: Path) -> None:
    engine, store, llm, logger, index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)

    llm.extract_result = Err(AppError(AppErrorKind.LLM, "extract failed"))
    assert isinstance(await engine.submit_message("default", "one"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in logger.entries)
    )
    first_failure = [e for e in logger.entries if e.event == "post_turn_memory_failed"][
        0
    ]
    assert "extract failed" in first_failure.message

    llm.extract_result = Ok(MemoryExtractionPlan())
    llm.extract_raises = RuntimeError("extract boom")
    assert isinstance(await engine.submit_message("default", "two"), Ok)
    await _wait_for(
        lambda: sum(e.event == "post_turn_memory_failed" for e in logger.entries) >= 2
    )
    assert (
        "extract boom"
        in [e.message for e in logger.entries if e.event == "post_turn_memory_failed"][
            -1
        ]
    )
    llm.extract_raises = None

    await engine.aclose()

    failure_cases: list[tuple[str, MemoryExtractionPlan]] = [
        (
            "core",
            MemoryExtractionPlan(
                core_ops=(
                    CoreMemoryOp(
                        action="append",
                        block=MemoryBlock.FACTS,
                        content="",
                        reason="r",
                    ),
                )
            ),
        ),
        (
            "user",
            MemoryExtractionPlan(
                user_ops=(UserMemoryOp(action="append", content="", reason="r"),)
            ),
        ),
        (
            "note",
            MemoryExtractionPlan(
                note_ops=(
                    NoteUpdateOp(
                        slug="work",
                        heading="H",
                        action="append",
                        content="",
                        reason="r",
                    ),
                )
            ),
        ),
    ]
    for label, failure_plan in failure_cases:
        case_engine, _store, case_llm, case_logger, _index = _make_engine(
            tmp_path / label
        )
        assert isinstance(await case_engine.start(), Ok)
        case_llm.extract_result = Ok(failure_plan)
        assert isinstance(await case_engine.submit_message("default", label), Ok)
        await _wait_for(
            lambda case_logger=case_logger: any(
                e.event == "post_turn_memory_failed" for e in case_logger.entries
            )
        )
        failure_message = [
            e.message
            for e in case_logger.entries
            if e.event == "post_turn_memory_failed"
        ][-1]
        assert "Cannot append empty text." in failure_message
        await case_engine.aclose()

    workspace_faults = (
        ("list_files", AppError(AppErrorKind.STORAGE, "list failed")),
        ("read_daily", AppError(AppErrorKind.STORAGE, "daily failed")),
        ("write_files_atomic", AppError(AppErrorKind.STORAGE, "write failed")),
    )
    for name, error in workspace_faults:
        fault = _FaultWorkspace(tmp_path / f"ws-{name}" / "memory")
        case_engine, _store, case_llm, case_logger, _index = _make_engine(
            tmp_path / f"ws-{name}", workspace=fault
        )
        assert isinstance(await case_engine.start(), Ok)
        fault.failures[name] = error
        case_llm.extract_result = Ok(
            MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="entry"),))
        )
        assert isinstance(await case_engine.submit_message("default", name), Ok)
        await _wait_for(
            lambda case_logger=case_logger: any(
                e.event == "post_turn_memory_failed" for e in case_logger.entries
            )
        )
        assert (
            error.message
            in [
                e.message
                for e in case_logger.entries
                if e.event == "post_turn_memory_failed"
            ][-1]
        )
        await case_engine.aclose()

    for name, error in (
        ("commit_memory_batch", AppError(AppErrorKind.STORAGE, "audit failed")),
    ):
        case_engine, case_store, case_llm, case_logger, _index = _make_engine(
            tmp_path / f"store-{name}"
        )
        assert isinstance(await case_engine.start(), Ok)
        case_llm.extract_result = Ok(
            MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="entry"),))
        )
        case_store.failures[name] = error
        assert isinstance(await case_engine.submit_message("default", name), Ok)
        await _wait_for(
            lambda case_logger=case_logger: any(
                e.event == "post_turn_memory_failed" for e in case_logger.entries
            )
        )
        assert (
            "audit failed"
            in [
                e.message
                for e in case_logger.entries
                if e.event == "post_turn_memory_failed"
            ][-1]
        )
        await case_engine.aclose()

    sync_engine, _store, sync_llm, sync_logger, sync_index = _make_engine(
        tmp_path / "syncfail"
    )
    assert isinstance(await sync_engine.start(), Ok)
    sync_llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="entry"),))
    )
    sync_index.sync_fail_at = 3
    assert isinstance(await sync_engine.submit_message("default", "sync"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in sync_logger.entries)
    )
    assert (
        "sync failed"
        in [
            e.message
            for e in sync_logger.entries
            if e.event == "post_turn_memory_failed"
        ][-1]
    )
    await sync_engine.aclose()
    del index


@pytest.mark.anyio
async def test_engine_compaction_success_and_failures(tmp_path: Path) -> None:
    engine, store, llm, logger, index = _make_engine(
        tmp_path, COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    llm.compact_result = Ok(
        CompactionOutput(summary="compacted summary", daily_digest="digest body")
    )
    assert isinstance(await engine.submit_message("default", "first"), Ok)
    assert isinstance(await engine.submit_message("default", "second"), Ok)
    await _wait_for(
        lambda: (
            any(e.event == "post_turn_compaction_failed" for e in logger.entries)
            is False
            and bool(llm.compact_calls)
        )
    )
    await _wait_for(lambda: _compaction_count(store) >= 2)
    compaction = store.get_compaction("default")
    assert isinstance(compaction, Ok)
    assert compaction.value is not None
    assert compaction.value.compacted_message_count >= 2
    daily = list((tmp_path / "memory" / "daily").glob("*.md"))
    await _wait_for(
        lambda: any("digest body" in path.read_text(encoding="utf-8") for path in daily)
    )

    third = await engine.submit_message("default", "third")
    assert isinstance(third, Ok)
    await _wait_for(
        lambda: any(
            call["previous_summary"] == "compacted summary"
            for call in llm.compact_calls
        )
    )
    snapshot = await engine.context_snapshot("default")
    assert isinstance(snapshot, Ok)
    assert snapshot.value.rolling_summary == "compacted summary"
    assert snapshot.value.compacted_until_message_id is not None
    await engine.aclose()

    summaries: list[dict[str, object]] = []
    for name, setup in (
        ("compact", "compact_error"),
        ("save", "save_error"),
        ("daily", "daily_error"),
        ("write", "write_error"),
        ("audit", "audit_error"),
        ("sync", "sync_error"),
        ("get", "get_error"),
        ("messages", "messages_error"),
        ("state", "state_error"),
    ):
        fault = (
            _FaultWorkspace(
                tmp_path / name / "memory",
                failures={
                    {
                        "daily_error": "read_daily",
                        "write_error": "write_files_atomic",
                    }[setup]: AppError(AppErrorKind.STORAGE, f"{setup} failed")
                },
            )
            if setup in {"daily_error", "write_error"}
            else None
        )
        case_engine, case_store, case_llm, case_logger, case_index = _make_engine(
            tmp_path / name, workspace=fault, COMPACTION_TRIGGER_TOKENS="1"
        )
        case_llm.compact_result = Ok(
            CompactionOutput(summary="summary", daily_digest="digest")
        )
        if setup == "compact_error":
            case_llm.compact_result = Err(
                AppError(AppErrorKind.LLM, "compaction failed")
            )
        elif setup == "save_error":
            case_store.failures["save_compaction"] = AppError(
                AppErrorKind.STORAGE, "save failed"
            )
        elif setup == "audit_error":
            case_store.failures["append_memory_audit"] = AppError(
                AppErrorKind.STORAGE, "audit failed"
            )
        elif setup == "sync_error":
            case_index.sync_fail_at = 3
        elif setup == "get_error":
            case_store.fail_on["get_compaction"] = {2}
        elif setup == "messages_error":
            case_store.fail_on["uncompacted_messages"] = {2}
        elif setup == "state_error":
            case_store.fail_on["get_state"] = {2}
        assert isinstance(await case_engine.start(), Ok)
        assert isinstance(await case_engine.submit_message("default", name), Ok)
        await _wait_for(
            lambda case_logger=case_logger: any(
                e.event == "post_turn_compaction_failed" for e in case_logger.entries
            )
        )
        assert isinstance(await case_engine.submit_message("default", f"{name}2"), Ok)
        summaries.append({"name": name, "count": len(case_logger.entries)})
        await case_engine.aclose()
    assert len(summaries) == 9

    exception_engine, _store, exception_llm, exception_logger, _index = _make_engine(
        tmp_path / "exception", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await exception_engine.start(), Ok)
    exception_llm.compact_raises = RuntimeError("compact boom")
    assert isinstance(await exception_engine.submit_message("default", "a"), Ok)
    assert isinstance(await exception_engine.submit_message("default", "b"), Ok)
    await _wait_for(
        lambda: any(
            e.event == "post_turn_compaction_failed" for e in exception_logger.entries
        )
    )
    await exception_engine.aclose()


@pytest.mark.anyio
async def test_engine_submit_message_failure_propagation(tmp_path: Path) -> None:
    engine, store, llm, _logger, index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    assert_err(
        await engine.submit_message("default", "   "),
        kind=AppErrorKind.VALIDATION,
        message_contains="must not be empty",
    )

    index.sync_error = AppError(AppErrorKind.LLM, "sync failed")
    assert_err(
        await engine.submit_message("default", "hi"),
        kind=AppErrorKind.LLM,
        message_contains="sync failed",
    )
    index.sync_error = None

    standing_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "standing",
        workspace=_FaultWorkspace(
            tmp_path / "standing" / "memory",
            failures={
                "read_standing": AppError(AppErrorKind.STORAGE, "standing failed")
            },
        ),
    )
    assert_err(
        await standing_engine.submit_message("default", "hi"),
        kind=AppErrorKind.STORAGE,
        message_contains="standing failed",
    )

    for name, error, kind in (
        (
            "get_compaction",
            AppError(AppErrorKind.STORAGE, "compaction failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "uncompacted_messages",
            AppError(AppErrorKind.STORAGE, "messages failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "get_state",
            AppError(AppErrorKind.STORAGE, "state failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "list_pending_notes",
            AppError(AppErrorKind.STORAGE, "pending failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "list_memory_access_stats",
            AppError(AppErrorKind.STORAGE, "stats failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "bump_epoch",
            AppError(AppErrorKind.STORAGE, "bump failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "save_context_request",
            AppError(AppErrorKind.STORAGE, "context record failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "append_messages",
            AppError(AppErrorKind.STORAGE, "append failed"),
            AppErrorKind.STORAGE,
        ),
        (
            "commit_turn",
            AppError(AppErrorKind.STORAGE, "commit failed"),
            AppErrorKind.STORAGE,
        ),
    ):
        store.failures[name] = error
        assert_err(
            await engine.submit_message("default", "hi"),
            kind=kind,
            message_contains=str(error.message),
        )
        store.failures.clear()

    index.search_error = AppError(AppErrorKind.LLM, "recall failed")
    assert_err(
        await engine.submit_message("default", "hi"),
        kind=AppErrorKind.LLM,
        message_contains="recall failed",
    )
    index.search_error = None

    llm.chat_result = Err(AppError(AppErrorKind.LLM, "chat failed"))
    assert_err(
        await engine.submit_message("default", "hi"),
        kind=AppErrorKind.LLM,
        message_contains="chat failed",
    )
    llm.chat_result = Ok(ChatReply("reply text"))

    llm.chat_calls = 0
    llm.chat_started = asyncio.Event()
    llm.chat_gate = asyncio.Event()
    first = asyncio.create_task(engine.submit_message("default", "first"))
    await llm.chat_started.wait()
    second = asyncio.create_task(engine.submit_message("default", "second"))
    await asyncio.sleep(0.05)
    assert llm.chat_calls == 1
    llm.chat_gate.set()
    assert all(isinstance(result, Ok) for result in await asyncio.gather(first, second))
    llm.chat_gate = None
    llm.chat_started = None

    budget_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "budget",
        CONTEXT_INPUT_BUDGET_TOKENS="3",
        COMPACTION_TRIGGER_TOKENS="1",
        RECALL_TOKEN_BUDGET="1",
    )
    assert isinstance(await budget_engine.start(), Ok)
    assert_err(
        await budget_engine.submit_message("default", "hi"),
        kind=AppErrorKind.VALIDATION,
        message_contains="tokens; budget is",
    )
    await budget_engine.aclose()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_context_snapshot_and_reset(tmp_path: Path) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    snapshot = await engine.context_snapshot("default")
    assert isinstance(snapshot, Ok)
    assert snapshot.value.conversation_id == "default"
    assert snapshot.value.epoch == 1
    assert snapshot.value.stable_prefix_sha256
    assert snapshot.value.counts == ConversationCounts(2, 0)
    assert snapshot.value.event_section == ""
    assert snapshot.value.recalled_chunks == ()
    assert snapshot.value.budget.total_tokens > 0

    for name, expected in (
        ("get_state", "state failed"),
        ("counts", "counts failed"),
        ("get_context_request", "request failed"),
    ):
        store.failures[name] = AppError(AppErrorKind.STORAGE, expected)
        assert_err(
            await engine.context_snapshot("default"),
            kind=AppErrorKind.STORAGE,
            message_contains=expected,
        )
        store.failures.clear()

    preview_engine, preview_store, _llm, _logger, _index = _make_engine(
        tmp_path / "ctx-preview"
    )
    assert isinstance(await preview_engine.start(), Ok)
    preview_store.failures["list_pending_notes"] = AppError(
        AppErrorKind.STORAGE, "pending failed"
    )
    assert_err(
        await preview_engine.context_snapshot("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="pending failed",
    )
    await preview_engine.aclose()

    standing_engine, _store, _llm, _logger, _index = _make_engine(
        tmp_path / "ctx-standing",
        workspace=_FaultWorkspace(
            tmp_path / "ctx-standing" / "memory",
            failures={
                "read_standing": AppError(AppErrorKind.STORAGE, "standing failed")
            },
        ),
    )
    assert_err(
        await standing_engine.context_snapshot("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="standing failed",
    )

    reset_engine, reset_store, _llm, _logger, _index = _make_engine(tmp_path / "reset")
    assert isinstance(await reset_engine.start(), Ok)
    assert isinstance(await reset_engine.submit_message("default", "hello"), Ok)
    assert isinstance(reset_engine.reset_conversation("default"), Ok)
    assert reset_engine.reset_conversation("default") == Ok(0)
    reset_store.failures["reset_conversation"] = AppError(
        AppErrorKind.STORAGE, "reset failed"
    )
    assert_err(
        reset_engine.reset_conversation("default"),
        kind=AppErrorKind.STORAGE,
        message_contains="reset failed",
    )
    await reset_engine.aclose()
    await engine.aclose()
    del llm


@pytest.mark.anyio
async def test_engine_events_push_timeline_and_conversations(tmp_path: Path) -> None:
    deliverer = _FakeDeliverer()
    engine, store, llm, logger, _index = _make_engine(tmp_path, deliverer=deliverer)
    assert isinstance(await engine.start(), Ok)
    (tmp_path / "memory" / "PROACTIVE_PREFERENCES.md").write_text(
        "# PROACTIVE\n\n- quiet mornings\n", encoding="utf-8"
    )

    llm.eval_result = Ok(
        EventDecision(
            action=EventAction.SPEAK,
            message="緊急です。",
            note="urgent",
            reason="alarm",
        )
    )
    first = await engine.ingest_event(
        "default", {"name": "alarm.high", "idempotency_key": "k1"}
    )
    assert isinstance(first, Ok)
    duplicate = await engine.ingest_event(
        "default", {"name": "alarm.high", "idempotency_key": "k1"}
    )
    assert isinstance(duplicate, Ok)
    assert duplicate.value.duplicate is True
    assert duplicate.value.event_id == first.value.event_id
    await _wait_settled(store, first.value.event_id)
    await _wait_for(lambda: deliverer.notices)
    assert deliverer.notices[0].speaker_name == "Sora"
    assert deliverer.notices[0].content == "緊急です。"
    assert deliverer.notices[0].conversation_id == "default"
    assert llm.last_eval is not None
    assert "quiet mornings" in llm.last_eval[1]

    llm.eval_result = Ok(
        EventDecision(
            action=EventAction.NOTE, message="", note="ambient note", reason="info"
        )
    )
    second = await engine.ingest_event(
        "default", {"name": "email.received", "idempotency_key": "k2"}
    )
    assert isinstance(second, Ok)
    await _wait_settled(store, second.value.event_id)

    reply = await engine.submit_message("default", "お知らせは？")
    assert isinstance(reply, Ok)
    assert reply.value.surfaced_event_ids == (second.value.event_id,)

    timeline = engine.get_timeline("default", limit=50)
    assert isinstance(timeline, Ok)
    assert any(item.origin is MessageOrigin.PROACTIVE for item in timeline.value)
    assert all(UUID(item.item_id).version == 7 for item in timeline.value)

    conversations = engine.list_conversations()
    assert isinstance(conversations, Ok)
    assert conversations.value[0].conversation_id == "default"
    assert conversations.value[0].last_message_origin is MessageOrigin.REPLY

    detail = engine.get_event(first.value.event_id)
    assert isinstance(detail, Ok)
    assert detail.value is not None
    assert detail.value.action is EventAction.SPEAK

    for name, expected in (
        ("list_timeline", "timeline failed"),
        ("list_conversations", "conversations failed"),
    ):
        store.failures[name] = AppError(AppErrorKind.STORAGE, expected)
        if name == "list_timeline":
            assert_err(
                engine.get_timeline("default"),
                kind=AppErrorKind.STORAGE,
                message_contains=expected,
            )
        else:
            assert_err(
                engine.list_conversations(),
                kind=AppErrorKind.STORAGE,
                message_contains=expected,
            )
        store.failures.clear()
    assert engine.get_event("missing") == Ok(None)
    assert isinstance(await engine.submit_message("default", "post"), Ok)
    await engine.aclose()
    assert deliverer.closed is True
    del logger


@pytest.mark.anyio
async def test_engine_event_worker_failures_and_redaction(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(
        tmp_path, redactions=(SecretStr("leak-secret"),)
    )
    assert isinstance(await engine.start(), Ok)

    store.failures["finalize_event"] = AppError(AppErrorKind.STORAGE, "fin err")
    finalize_failed = await engine.ingest_event(
        "default", {"name": "a.fin", "idempotency_key": "f1"}
    )
    assert isinstance(finalize_failed, Ok)
    await _wait_settled(store, finalize_failed.value.event_id)
    store.failures.clear()

    llm.eval_error_raises = RuntimeError("worker boom leak-secret")
    raised = await engine.ingest_event(
        "default", {"name": "a.raise", "idempotency_key": "f2"}
    )
    assert isinstance(raised, Ok)
    await _wait_settled(store, raised.value.event_id)
    loaded = store.get_event(raised.value.event_id)
    assert isinstance(loaded, Ok)
    assert loaded.value is not None
    assert "leak-secret" not in loaded.value.failure_reason
    assert "***" in loaded.value.failure_reason
    llm.eval_error_raises = None

    mem_engine, mem_store, _mem_llm, mem_logger, _mem_index = _make_engine(
        tmp_path / "mem",
        workspace=_FaultWorkspace(
            tmp_path / "mem" / "memory",
            failures={"read_standing": AppError(AppErrorKind.STORAGE, "mem err")},
        ),
    )
    standing_failed = await mem_engine.ingest_event(
        "default", {"name": "a.mem", "idempotency_key": "f3"}
    )
    assert isinstance(standing_failed, Ok)
    await _wait_settled(mem_store, standing_failed.value.event_id)
    assert any(e.event == "event_worker_failed" for e in mem_logger.entries)
    await mem_engine.aclose()

    llm.eval_result = Err(AppError(AppErrorKind.LLM, "eval boom"))
    eval_failed = await engine.ingest_event(
        "default", {"name": "a.eval", "idempotency_key": "f4"}
    )
    assert isinstance(eval_failed, Ok)
    await _wait_settled(store, eval_failed.value.event_id)

    assert len([e for e in logger.entries if e.event == "event_worker_failed"]) == 3
    timeline = engine.get_timeline("default", limit=50)
    assert isinstance(timeline, Ok)
    failed_items = [
        item for item in timeline.value if item.kind is TimelineKind.EVENT_FAILED
    ]
    assert failed_items

    store.failures["fail_event"] = AppError(AppErrorKind.STORAGE, "fail write")
    no_publish = await engine.ingest_event(
        "default", {"name": "a.fail", "idempotency_key": "f5"}
    )
    assert isinstance(no_publish, Ok)
    await _wait_for(
        lambda: (
            len([e for e in logger.entries if e.event == "event_worker_failed"]) >= 4
        )
    )
    store.failures.clear()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_push_delivery_failure_is_logged(tmp_path: Path) -> None:
    deliverer = _FakeDeliverer(public=None)
    deliverer.failure = RuntimeError("push boom leak-secret")
    engine, store, llm, logger, _index = _make_engine(
        tmp_path, deliverer=deliverer, redactions=(SecretStr("leak-secret"),)
    )
    assert isinstance(await engine.start(), Ok)
    llm.eval_result = Ok(
        EventDecision(
            action=EventAction.SPEAK, message="urgent", note="urgent", reason="alarm"
        )
    )
    receipt = await engine.ingest_event(
        "default", {"name": "alarm.high", "idempotency_key": "push-fail"}
    )
    assert isinstance(receipt, Ok)
    await _wait_settled(store, receipt.value.event_id)
    await _wait_for(
        lambda: any(e.event == "proactive_delivery_failed" for e in logger.entries)
    )
    errors = [e for e in logger.entries if e.event == "proactive_delivery_failed"]
    assert all("***" in entry.message for entry in errors)
    assert all("leak-secret" not in entry.message for entry in errors)
    assert not any(entry.event == "event_worker_failed" for entry in logger.entries)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_event_validation_and_store_errors(tmp_path: Path) -> None:
    engine, store, _llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    assert_err(
        await engine.ingest_event("default", {"name": "BAD"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid event field",
    )
    for name in ("ensure_conversation", "insert_event"):
        store.failures[name] = AppError(AppErrorKind.STORAGE, "io fail")
        assert_err(
            await engine.ingest_event("default", {"name": "ok.name"}),
            kind=AppErrorKind.STORAGE,
            message_contains="io fail",
        )
        store.failures.clear()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_subscribers_queue_overflow_and_aclose(tmp_path: Path) -> None:
    engine, _store, _llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    stream = engine.subscribe("overflow")
    first_pending = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    for index in range(66):
        assert isinstance(await engine.submit_message("overflow", f"msg-{index}"), Ok)
    first = await asyncio.wait_for(first_pending, timeout=5)
    assert first.content == "msg-0"
    assert first.origin is MessageOrigin.USER
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(stream.__anext__(), timeout=5)
    await stream.aclose()

    closing = engine.subscribe("closing")
    pending = asyncio.create_task(closing.__anext__())
    await asyncio.sleep(0)
    await engine.aclose()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, timeout=5)
    await closing.aclose()


@pytest.mark.anyio
async def test_engine_subscriber_cleanup_and_post_turn_cancellation(
    tmp_path: Path,
) -> None:
    engine, _store, llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    first = engine.subscribe("shared")
    second = engine.subscribe("shared")
    first_item = asyncio.create_task(first.__anext__())
    second_item = asyncio.create_task(second.__anext__())
    await asyncio.sleep(0)
    assert isinstance(await engine.submit_message("shared", "hello"), Ok)
    assert (await first_item).content == "hello"
    assert (await second_item).content == "hello"
    assert (await first.__anext__()).content == "reply text"
    assert (await second.__anext__()).content == "reply text"
    await first.aclose()
    await second.aclose()
    assert "shared" not in getattr(engine, _SUBSCRIBERS_NAME)

    llm.extract_started = asyncio.Event()
    llm.extract_gate = asyncio.Event()
    assert isinstance(await engine.submit_message("pending", "hello"), Ok)
    await llm.extract_started.wait()
    await engine.aclose()
    llm.extract_gate.set()


def test_engine_timeline_cursor_ordering_and_default_clock(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = _FaultStore(settings.db_path)
    workspace = MemoryWorkspace(settings.memory_dir)
    index = _StubIndex(tmp_path / "memory_index.db")
    llm = _FakeLlm()
    engine = CharacterEngine(
        store,
        workspace,
        index,
        _FakeEmbeddings(),
        llm,
        settings,
        _SpyLogger(),
    )

    async def run() -> None:
        assert isinstance(await engine.start(), Ok)
        for text in ("one", "two", "three"):
            assert isinstance(await engine.submit_message("default", text), Ok)
        timeline = engine.get_timeline("default", limit=10)
        assert isinstance(timeline, Ok)
        items = timeline.value
        assert len(items) == 6
        assert all(UUID(item.item_id).version == 7 for item in items)
        assert engine.get_timeline("default", limit=0) == Ok(())
        assert engine.get_timeline("default", after_id=items[-1].item_id) == Ok(())
        await engine.aclose()

    asyncio.run(run())


@pytest.mark.anyio
async def test_engine_post_turn_read_and_note_failures(tmp_path: Path) -> None:
    standing_fault = _FaultWorkspace(tmp_path / "standing-late" / "memory")
    engine, _store, _llm, logger, _index = _make_engine(
        tmp_path / "standing-late", workspace=standing_fault
    )
    assert isinstance(await engine.start(), Ok)
    standing_fault.fail_on_read_standing = 3
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in logger.entries)
    )
    assert (
        "standing failed"
        in [e.message for e in logger.entries if e.event == "post_turn_memory_failed"][
            -1
        ]
    )
    await engine.aclose()

    note_fault = _FaultWorkspace(
        tmp_path / "note-read" / "memory",
        failures={"read_note": AppError(AppErrorKind.STORAGE, "note read failed")},
    )
    note_engine, _store, note_llm, note_logger, _index = _make_engine(
        tmp_path / "note-read", workspace=note_fault
    )
    assert isinstance(await note_engine.start(), Ok)
    note_llm.extract_result = Ok(
        MemoryExtractionPlan(
            note_ops=(
                NoteUpdateOp(
                    slug="work",
                    heading="Projects",
                    action="append",
                    content="- alpha",
                    reason="r",
                ),
            )
        )
    )
    assert isinstance(await note_engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in note_logger.entries)
    )
    assert (
        "note read failed"
        in [
            e.message
            for e in note_logger.entries
            if e.event == "post_turn_memory_failed"
        ][-1]
    )
    await note_engine.aclose()

    slug_fault = _FaultWorkspace(
        tmp_path / "note-slug" / "memory",
        failures={"read_note": AppError(AppErrorKind.STORAGE, "note read failed")},
    )
    slug_engine, _store, slug_llm, slug_logger, _index = _make_engine(
        tmp_path / "note-slug", workspace=slug_fault
    )
    assert isinstance(await slug_engine.start(), Ok)
    slug_llm.extract_result = Ok(
        MemoryExtractionPlan(
            note_ops=(
                NoteUpdateOp(
                    slug="../escape",
                    heading="Projects",
                    action="append",
                    content="- alpha",
                    reason="r",
                ),
            )
        )
    )
    assert isinstance(await slug_engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in slug_logger.entries)
    )
    slug_failure = [
        e.message for e in slug_logger.entries if e.event == "post_turn_memory_failed"
    ][-1]
    assert "Note slug" in slug_failure
    assert "note read failed" not in slug_failure
    assert not any(
        rel_path.startswith("notes/") for rel_path in slug_fault.read_optional_calls
    )
    await slug_engine.aclose()


@pytest.mark.anyio
async def test_engine_compaction_without_digest(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(
        tmp_path, COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "first"), Ok)
    assert isinstance(await engine.submit_message("default", "second"), Ok)
    await _wait_for(lambda: _compaction_summary(store) == "compacted summary")
    assert llm.compact_calls
    assert not any(e.event == "post_turn_compaction_failed" for e in logger.entries)
    daily = list((tmp_path / "memory" / "daily").glob("*.md"))
    assert not any(
        "会話ダイジェスト" in path.read_text(encoding="utf-8") for path in daily
    )
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_budget_overflow_in_event_and_context(tmp_path: Path) -> None:
    engine, store, _llm, _logger, _index = _make_engine(
        tmp_path,
        CONTEXT_INPUT_BUDGET_TOKENS="3",
        COMPACTION_TRIGGER_TOKENS="1",
        RECALL_TOKEN_BUDGET="1",
    )
    assert isinstance(await engine.start(), Ok)
    receipt = await engine.ingest_event(
        "default", {"name": "alarm.high", "idempotency_key": "budget"}
    )
    assert isinstance(receipt, Ok)
    await _wait_settled(store, receipt.value.event_id)
    loaded = store.get_event(receipt.value.event_id)
    assert isinstance(loaded, Ok)
    assert loaded.value is not None
    assert loaded.value.status is EventStatus.FAILED

    assert_err(
        await engine.context_snapshot("default"),
        kind=AppErrorKind.VALIDATION,
        message_contains="tokens; budget is",
    )
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_aclose_drains_full_subscriber_queue(tmp_path: Path) -> None:
    engine, _store, _llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    stream = engine.subscribe("full")
    first_pending = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    assert isinstance(await engine.submit_message("full", "warmup"), Ok)
    assert (await first_pending).content == "warmup"
    for index in range(64):
        assert isinstance(await engine.submit_message("full", f"msg-{index}"), Ok)
    await engine.aclose()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(stream.__anext__(), timeout=5)
    await stream.aclose()


@pytest.mark.anyio
async def test_engine_subscriber_branch_when_others_remain(tmp_path: Path) -> None:
    engine, _store, _llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    first = engine.subscribe("branch")
    second = engine.subscribe("branch")
    first_pending = asyncio.create_task(first.__anext__())
    second_pending = asyncio.create_task(second.__anext__())
    await asyncio.sleep(0)
    assert isinstance(await engine.submit_message("branch", "hello"), Ok)
    assert (await first_pending).content == "hello"
    assert (await second_pending).content == "hello"
    assert (await first.__anext__()).content == "reply text"
    assert (await second.__anext__()).content == "reply text"
    await first.aclose()
    assert len(getattr(engine, _SUBSCRIBERS_NAME)["branch"]) == 1
    assert isinstance(await engine.submit_message("branch", "again"), Ok)
    assert (await second.__anext__()).content == "again"
    assert (await second.__anext__()).content == "reply text"
    await second.aclose()


@pytest.mark.anyio
async def test_engine_subscriber_normal_exit_keeps_other_subscription(
    tmp_path: Path,
) -> None:
    engine, _store, _llm, _logger, _index = _make_engine(tmp_path)
    assert isinstance(await engine.start(), Ok)
    stream = engine.subscribe("normal")
    pending = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    assert isinstance(await engine.submit_message("normal", "hello"), Ok)
    assert (await pending).content == "hello"
    for index in range(65):
        assert isinstance(await engine.submit_message("normal", f"flood-{index}"), Ok)
    other = engine.subscribe("normal")
    other_pending = asyncio.create_task(other.__anext__())
    await asyncio.sleep(0)
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    assert len(getattr(engine, _SUBSCRIBERS_NAME)["normal"]) == 1
    assert isinstance(await engine.submit_message("normal", "after"), Ok)
    assert (await other_pending).content == "after"
    await other.aclose()
    await engine.aclose()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_recovers_orphaned_received_events_on_start(
    tmp_path: Path,
) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path / "recover")
    now = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    assert isinstance(store.ensure_conversation("default", now), Ok)
    inserted = store.insert_event(
        EventRecord(
            event_id="evt_recovered",
            conversation_id="default",
            idempotency_key="recovered-1",
            name="email.received",
            source="mail",
            occurred_at=now,
            received_at=now,
            status=EventStatus.RECEIVED,
            action=EventAction.IGNORE,
            reason="",
            note="",
            payload_json="{}",
            failure_reason="",
            surfaced_at=None,
        )
    )
    assert isinstance(inserted, Ok)
    pending = store.list_received_events()
    assert isinstance(pending, Ok)
    assert [item.envelope.event_id for item in pending.value] == ["evt_recovered"]
    assert all(isinstance(item, PendingEvent) for item in pending.value)

    assert isinstance(await engine.start(), Ok)
    await _wait_settled(store, "evt_recovered")
    listed = store.list_pending_notes("default")
    assert isinstance(listed, Ok)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_submit_message_cancellation_cancels_turn_task(
    tmp_path: Path,
) -> None:
    engine, _store, llm, _logger, _index = _make_engine(tmp_path / "cancel")
    assert isinstance(await engine.start(), Ok)
    llm.chat_started = asyncio.Event()
    llm.chat_gate = asyncio.Event()
    task = asyncio.create_task(engine.submit_message("default", "slow"))
    await llm.chat_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    llm.chat_gate.set()
    await asyncio.sleep(0)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_limits_concurrent_event_evaluations(tmp_path: Path) -> None:
    engine, store, llm, _logger, _index = _make_engine(
        tmp_path / "limit", EVENT_MAX_CONCURRENCY="2"
    )
    assert isinstance(await engine.start(), Ok)
    llm.eval_gate = asyncio.Event()
    llm.eval_started = asyncio.Event()
    receipts = []
    for index in range(3):
        receipt = await engine.ingest_event(
            "default", {"name": "alarm.high", "idempotency_key": f"limit-{index}"}
        )
        assert isinstance(receipt, Ok)
        receipts.append(receipt.value.event_id)
    await _wait_for(lambda: llm.max_active_evals == 2)
    assert llm.active_evals == 2
    llm.eval_gate.set()
    llm.eval_started.clear()
    await _wait_settled(store, *receipts)
    assert llm.max_active_evals == 2
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_persists_and_publishes_user_message_before_llm(
    tmp_path: Path,
) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path / "pre-llm")
    assert isinstance(await engine.start(), Ok)
    stream = engine.subscribe("default")
    pending = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    llm.chat_started = asyncio.Event()
    llm.chat_gate = asyncio.Event()
    turn = asyncio.create_task(engine.submit_message("default", "hello"))
    await llm.chat_started.wait()

    published = await asyncio.wait_for(pending, timeout=5)
    assert (published.content, published.origin) == ("hello", MessageOrigin.USER)
    during = store.uncompacted_messages("default")
    assert isinstance(during, Ok)
    assert [message.content for message in during.value] == ["hello"]

    llm.chat_gate.set()
    outcome = await turn
    assert isinstance(outcome, Ok)
    after = store.uncompacted_messages("default")
    assert isinstance(after, Ok)
    assert [message.content for message in after.value] == ["hello", "reply text"]
    await stream.aclose()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_requests_are_ordered_and_resume_after_restart(
    tmp_path: Path,
) -> None:
    root = tmp_path / "durable"
    engine, store, llm, logger, _index = _make_engine(root)
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.start(), Ok)
    llm.extract_started = asyncio.Event()
    llm.extract_gate = asyncio.Event()
    first = await engine.submit_message("default", "first")
    assert isinstance(first, Ok)
    await llm.extract_started.wait()
    second = await asyncio.wait_for(
        engine.submit_message("default", "second"), timeout=5
    )
    assert isinstance(second, Ok)
    pending = store.list_pending_memory_requests()
    assert isinstance(pending, Ok)
    assert len(pending.value) == 2
    await engine.aclose()
    llm.extract_gate.set()

    resumed_engine, resumed_store, resumed_llm, resumed_logger, _index = _make_engine(
        root
    )
    resumed_llm.extract_queue = [
        Ok(
            MemoryExtractionPlan(
                core_ops=(
                    CoreMemoryOp(
                        action="append",
                        block=MemoryBlock.FACTS,
                        content="- first fact",
                        reason="first",
                    ),
                )
            )
        ),
        Ok(
            MemoryExtractionPlan(
                core_ops=(
                    CoreMemoryOp(
                        action="replace",
                        block=MemoryBlock.FACTS,
                        old_text="- first fact",
                        content="- corrected fact",
                        reason="correction",
                    ),
                )
            )
        ),
    ]
    assert isinstance(await resumed_engine.start(), Ok)
    await _wait_memory_settled(resumed_store)
    assert [call["user_text"] for call in resumed_llm.extract_calls] == [
        "first",
        "second",
    ]
    memory = (root / "memory" / "MEMORY.md").read_text(encoding="utf-8")
    assert "- corrected fact" in memory
    assert "- first fact" not in memory
    assert logger.entries == []
    assert resumed_logger.entries == []
    await resumed_engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_extraction_does_not_overtake_earlier_reservation(
    tmp_path: Path,
) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path / "overtake")
    assert isinstance(await engine.start(), Ok)
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    llm.chat_gates["first"] = asyncio.Event()
    llm.chat_started_by_text["first"] = asyncio.Event()
    first = asyncio.create_task(engine.submit_message("conv_a", "first"))
    await llm.chat_started_by_text["first"].wait()

    second = await engine.submit_message("conv_b", "second")
    assert isinstance(second, Ok)
    await asyncio.sleep(0.05)
    assert llm.extract_calls == []

    llm.chat_gates["first"].set()
    assert isinstance(await first, Ok)
    await _wait_memory_settled(store)
    assert [call["user_text"] for call in llm.extract_calls] == ["first", "second"]
    assert all(call["assistant_text"] is not None for call in llm.extract_calls)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_start_promotes_reserved_user_only_request(tmp_path: Path) -> None:
    root = tmp_path / "reserved-restart"
    seed, seed_store, _llm, _logger, _index = _make_engine(root)
    assert isinstance(await seed.start(), Ok)
    when = datetime(2026, 5, 1, 11, 0, tzinfo=UTC)
    reserved = seed_store.append_messages(
        "default",
        (("user", MessageOrigin.USER, "orphan statement", None),),
        when,
        reserve_memory=True,
    )
    assert isinstance(reserved, Ok)
    await seed.aclose()

    resumed, resumed_store, resumed_llm, _logger, _index = _make_engine(root)
    resumed_llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="orphan"),))
    )
    assert isinstance(await resumed.start(), Ok)
    await _wait_memory_settled(resumed_store)
    assert [call["user_text"] for call in resumed_llm.extract_calls] == [
        "orphan statement"
    ]
    assert resumed_llm.extract_calls[0]["assistant_text"] is None
    daily = list((root / "memory" / "daily").glob("*.md"))
    assert daily
    assert "user_only_tainted_turn" in daily[0].read_text(encoding="utf-8")
    await resumed.aclose()


@pytest.mark.anyio
async def test_engine_failed_rollback_blocks_memory_reads_until_repaired(
    tmp_path: Path,
) -> None:
    root = tmp_path / "poisoned"
    fault = _FaultWorkspace(root / "memory")
    engine, store, llm, logger, _index = _make_engine(root, workspace=fault)
    assert isinstance(await engine.start(), Ok)
    daily_path = root / "memory" / "daily" / "2026-05-01.md"
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily_path.write_text("# Daily\n\n", encoding="utf-8")
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    store.failures["commit_memory_batch"] = AppError(
        AppErrorKind.STORAGE, "commit failed"
    )
    fault.fail_write_at = 2
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any("memory rollback failed" in e.message for e in logger.entries)
    )
    assert fault.blocked_error is not None
    assert "fact" in daily_path.read_text(encoding="utf-8")

    assert_err(
        await engine.submit_message("default", "blocked"),
        kind=AppErrorKind.STORAGE,
        message_contains="memory rollback failed",
    )
    assert_err(
        engine.get_memory_snapshot(),
        kind=AppErrorKind.STORAGE,
        message_contains="memory rollback failed",
    )
    toolbox = ChatToolbox(
        store,
        fault,
        _StubIndex(root / "toolbox_index.db"),
        _FakeEmbeddings(),
        "default",
        recall_token_budget=123,
        clock=lambda: datetime(2026, 5, 1, 10, 0, tzinfo=UTC),
    )
    assert (await toolbox.memory_list("daily/")).startswith(
        "Could not list memory files:"
    )
    assert (await toolbox.memory_grep("fact")).startswith(
        "Could not grep memory files:"
    )
    assert (await toolbox.memory_read("MEMORY.md")).startswith(
        "Could not read memory file:"
    )
    assert (await toolbox.memory_search("fact")).startswith("Memory search failed:")
    assert toolbox.fatal_error is not None

    store.failures.clear()
    fault.fail_write_at = None
    assert isinstance(await engine.start(), Ok)
    assert fault.blocked_error is None
    assert daily_path.read_text(encoding="utf-8").count("fact") == 1
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_writer_pending_read_failure_is_logged(
    tmp_path: Path,
) -> None:
    engine, store, _llm, logger, _index = _make_engine(tmp_path / "pending-read")
    assert isinstance(await engine.start(), Ok)
    store.failures["list_pending_memory_requests"] = AppError(
        AppErrorKind.STORAGE, "pending bad"
    )
    assert isinstance(await engine.submit_message("default", "wake"), Ok)
    await _wait_for(lambda: any("pending bad" in e.message for e in logger.entries))
    store.failures.clear()
    assert isinstance(await engine.submit_message("default", "repair"), Ok)
    await _wait_memory_settled(store)
    messages = store.uncompacted_messages("default")
    assert isinstance(messages, Ok)
    assert [message.content for message in messages.value] == [
        "wake",
        "reply text",
        "repair",
        "reply text",
    ]
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_start_reports_promotion_and_recovery_sync_failures(
    tmp_path: Path,
) -> None:
    promote_root = tmp_path / "promote-fail"
    promote_store = _FaultStore(
        promote_root / "state.db",
        failures={
            "promote_reserved_memory_requests": AppError(
                AppErrorKind.STORAGE, "promote bad"
            )
        },
    )
    promote_engine, *_ = _make_engine(promote_root, store=promote_store)
    assert_err(
        await promote_engine.start(),
        kind=AppErrorKind.STORAGE,
        message_contains="promote bad",
    )

    sync_root = tmp_path / "recovery-sync"
    seed, seed_store, *_ = _make_engine(sync_root)
    assert isinstance(await seed.start(), Ok)
    _manual_batch(seed_store)
    await seed.aclose()
    sync_engine, _store, _llm, _logger, sync_index = _make_engine(sync_root)
    sync_index.sync_fail_at = 1
    assert_err(
        await sync_engine.start(),
        kind=AppErrorKind.LLM,
        message_contains="sync failed",
    )


@pytest.mark.anyio
async def test_engine_commit_failure_restores_existing_files(tmp_path: Path) -> None:
    root = tmp_path / "restore-existing"
    engine, store, llm, logger, _index = _make_engine(root)
    assert isinstance(await engine.start(), Ok)
    daily_path = root / "memory" / "daily" / "2026-05-01.md"
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily_path.write_text("# Daily\n\n", encoding="utf-8")
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    store.failures["commit_memory_batch"] = AppError(
        AppErrorKind.STORAGE, "commit failed"
    )
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: any("commit failed" in e.message for e in logger.entries))
    assert daily_path.read_text(encoding="utf-8") == "# Daily\n\n"
    store.failures.clear()
    assert isinstance(await engine.start(), Ok)
    assert daily_path.read_text(encoding="utf-8").count("fact") == 1
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_rollback_read_failure_blocks_memory(tmp_path: Path) -> None:
    root = tmp_path / "rollback-read"
    fault = _FaultWorkspace(root / "memory")
    engine, store, llm, logger, _index = _make_engine(root, workspace=fault)
    assert isinstance(await engine.start(), Ok)
    daily_path = root / "memory" / "daily" / "2026-05-01.md"
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily_path.write_text("# Daily\n\n", encoding="utf-8")
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    store.failures["commit_memory_batch"] = AppError(
        AppErrorKind.STORAGE, "commit failed"
    )
    fault.fail_snapshot_at = 2
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: any("snapshot failed" in e.message for e in logger.entries))
    assert fault.blocked_error is not None
    assert "fact" in daily_path.read_text(encoding="utf-8")
    store.failures.clear()
    fault.fail_snapshot_at = None
    assert isinstance(await engine.start(), Ok)
    assert fault.blocked_error is None
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_rollback_removal_failure_blocks_memory(tmp_path: Path) -> None:
    root = tmp_path / "rollback-remove"
    fault = _FaultWorkspace(root / "memory")
    engine, store, llm, logger, _index = _make_engine(root, workspace=fault)
    assert isinstance(await engine.start(), Ok)
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    store.failures["commit_memory_batch"] = AppError(
        AppErrorKind.STORAGE, "commit failed"
    )
    fault.fail_remove = True
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: any("remove failed" in e.message for e in logger.entries))
    assert fault.blocked_error == AppError(
        AppErrorKind.STORAGE,
        "commit failed; memory rollback failed: remove failed",
    )
    daily_path = root / "memory" / "daily" / "2026-05-01.md"
    assert daily_path.read_text(encoding="utf-8").count("fact") == 1
    store.failures.clear()
    fault.fail_remove = False
    assert isinstance(await engine.start(), Ok)
    assert fault.blocked_error is None
    assert fault.remove_calls == 1
    assert daily_path.read_text(encoding="utf-8").count("fact") == 1
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_context_snapshot_is_the_persisted_main_request(
    tmp_path: Path,
) -> None:
    root = tmp_path / "persisted-context"
    engine, _store, llm, _logger, _index = _make_engine(root)
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    assert llm.last_context is not None
    before = await engine.context_snapshot("default")
    assert isinstance(before, Ok)
    assert before.value.stable_prefix == llm.last_context.stable_prefix
    assert before.value.rolling_summary == llm.last_context.rolling_summary
    assert before.value.turn_context == llm.last_context.turn_context
    assert before.value.event_section == llm.last_context.event_section
    assert before.value.budget == llm.last_context.budget
    assert before.value.requested_at is not None

    memory_md = root / "memory" / "MEMORY.md"
    memory_md.write_text("# MEMORY\n\n" + "x" * 200_000, encoding="utf-8")
    (root / "memory" / "notes" / "late.md").write_text(
        "## Late\n\nlate note\n", encoding="utf-8"
    )
    after = await engine.context_snapshot("default")
    assert isinstance(after, Ok)
    assert after.value == before.value
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_context_snapshot_stale_epoch_falls_back_to_preview(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stale-epoch"
    engine, _store, _llm, _logger, _index = _make_engine(root)
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    with closing(sqlite3.connect(root / "state.db")) as connection:
        connection.execute(
            "UPDATE context_requests SET epoch = ? WHERE conversation_id = ?",
            (99, "default"),
        )
        connection.commit()
    preview = await engine.context_snapshot("default")
    assert isinstance(preview, Ok)
    assert preview.value.requested_at is None
    assert preview.value.recalled_chunks == ()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_cancelled_later_chat_does_not_cancel_acknowledged_memory(
    tmp_path: Path,
) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path / "cancel-memory")
    assert isinstance(await engine.start(), Ok)
    llm.extract_started = asyncio.Event()
    llm.extract_gate = asyncio.Event()
    llm.chat_started = asyncio.Event()
    first = await engine.submit_message("default", "first")
    assert isinstance(first, Ok)
    await llm.extract_started.wait()

    llm.chat_gate = asyncio.Event()
    llm.chat_started = asyncio.Event()
    later = asyncio.create_task(engine.submit_message("default", "later"))
    await llm.chat_started.wait()
    later.cancel()
    with pytest.raises(asyncio.CancelledError):
        await later
    llm.chat_gate.set()
    llm.extract_gate.set()
    await _wait_memory_settled(store)
    requests = store.list_pending_memory_requests()
    assert requests == Ok(())
    assert [call["user_text"] for call in llm.extract_calls] == ["first", "later"]
    assert llm.extract_calls[1]["assistant_text"] is None
    assert store.list_memory_audit(limit=50) == Ok(())
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_recovers_partial_batch_without_double_append(
    tmp_path: Path,
) -> None:
    root = tmp_path / "partial"
    engine, store, llm, logger, _index = _make_engine(root)
    assert isinstance(await engine.start(), Ok)
    llm.extract_result = Ok(
        MemoryExtractionPlan(
            daily_entries=(DailyExtractionItem(summary="durable fact"),)
        )
    )
    store.fail_on["commit_memory_batch"] = {1}
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in logger.entries)
    )
    prepared = store.prepared_memory_batches()
    assert isinstance(prepared, Ok)
    assert len(prepared.value) == 1
    daily_path = tmp_path / "partial" / "memory" / "daily" / "2026-05-01.md"
    assert not daily_path.exists()
    toolbox = ChatToolbox(
        store,
        MemoryWorkspace(tmp_path / "partial" / "memory"),
        _StubIndex(tmp_path / "partial" / "toolbox_index.db"),
        _FakeEmbeddings(),
        "default",
        recall_token_budget=123,
        clock=lambda: datetime(2026, 5, 1, 10, 0, tzinfo=UTC),
    )
    assert await toolbox.memory_list("daily/") == "No memory files matched."
    await engine.aclose()

    recovered_engine, recovered_store, _llm, _logger, _index = _make_engine(root)
    assert isinstance(await recovered_engine.start(), Ok)
    assert recovered_store.prepared_memory_batches() == Ok(())
    assert recovered_store.list_pending_memory_requests() == Ok(())
    daily = daily_path.read_text(encoding="utf-8")
    assert daily.count("durable fact") == 1
    audits = recovered_store.list_memory_audit(limit=50)
    assert isinstance(audits, Ok)
    assert len(audits.value) == 1
    await recovered_engine.aclose()

    replay_engine, replay_store, _llm, _logger, _index = _make_engine(root)
    assert isinstance(await replay_engine.start(), Ok)
    assert daily_path.read_text(encoding="utf-8").count("durable fact") == 1
    replay_audits = replay_store.list_memory_audit(limit=50)
    assert isinstance(replay_audits, Ok)
    assert len(replay_audits.value) == 1
    await replay_engine.aclose()


@pytest.mark.anyio
async def test_engine_reset_discards_delayed_compaction(tmp_path: Path) -> None:
    engine, store, llm, _logger, _index = _make_engine(
        tmp_path / "reset-compaction", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    llm.compact_started = asyncio.Event()
    llm.compact_gate = asyncio.Event()
    llm.compact_result = Ok(
        CompactionOutput(summary="stale summary", daily_digest="stale digest")
    )
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await llm.compact_started.wait()
    assert isinstance(engine.reset_conversation("default"), Ok)
    llm.compact_gate.set()
    await asyncio.sleep(0.1)
    assert store.get_compaction("default") == Ok(None)
    daily = list((tmp_path / "reset-compaction" / "memory" / "daily").glob("*.md"))
    assert not any("stale digest" in path.read_text(encoding="utf-8") for path in daily)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_overbudget_compacts_and_reassembles(tmp_path: Path) -> None:
    engine, store, llm, _logger, _index = _make_engine(
        tmp_path / "overbudget",
        CONTEXT_INPUT_BUDGET_TOKENS="4000",
        COMPACTION_TRIGGER_TOKENS="3000",
        RECALL_TOKEN_BUDGET="100",
    )
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "a" * 9000), Ok)
    second = await engine.submit_message("default", "b" * 9000)
    assert isinstance(second, Ok)
    assert llm.compact_calls
    assert _compaction_summary(store) == "compacted summary"
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_read_event_taints_reply_and_extraction(tmp_path: Path) -> None:
    engine, store, llm, _logger, _index = _make_engine(tmp_path / "read-trust")
    assert isinstance(await engine.start(), Ok)
    llm.chat_result = Ok(
        ChatReply("外部データを読みました。", used_untrusted_context=True)
    )
    llm.extract_result = Ok(
        MemoryExtractionPlan(
            daily_entries=(DailyExtractionItem(summary="should be user-only"),)
        )
    )
    outcome = await engine.submit_message("default", "信頼できる発話")
    assert isinstance(outcome, Ok)
    await _wait_memory_settled(store)
    assert llm.extract_calls[0]["assistant_text"] is None
    messages = store.uncompacted_messages("default")
    assert isinstance(messages, Ok)
    assert messages.value[-1].trusted is False
    daily = list((tmp_path / "read-trust" / "memory" / "daily").glob("*.md"))
    assert daily
    assert "user_only_tainted_turn" in daily[0].read_text(encoding="utf-8")
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_compaction_marks_untrusted_sources(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(
        tmp_path / "untrusted-compaction", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    now = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    committed = store.commit_turn(
        "default",
        (("assistant", MessageOrigin.PROACTIVE, "external observation", "evt_1"),),
        now=now,
        assistant_trusted=False,
    )
    assert isinstance(committed, Ok)
    llm.compact_result = Ok(CompactionOutput(summary="summary", daily_digest="digest"))
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: _compaction_exists(store))
    compaction = store.get_compaction("default")
    assert isinstance(compaction, Ok)
    assert compaction.value is not None
    assert compaction.value.trusted is False
    daily = list((tmp_path / "untrusted-compaction" / "memory" / "daily").glob("*.md"))
    await _wait_for(
        lambda: any(
            "external_observation" in path.read_text(encoding="utf-8") for path in daily
        )
    )
    assert not any(e.event == "post_turn_compaction_failed" for e in logger.entries)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_context_snapshot_reports_last_request(tmp_path: Path) -> None:
    hits = (_chunk(), _chunk("chunk-2", rel_path="notes/b.md"))
    engine, store, llm, _logger, _index = _make_engine(
        tmp_path / "last-request",
        index=_StubIndex(tmp_path / "last-request" / "memory_index.db", hits=hits),
    )
    assert isinstance(await engine.start(), Ok)
    initial = await engine.context_snapshot("default")
    assert isinstance(initial, Ok)
    assert initial.value.recalled_chunks == ()
    assert initial.value.requested_at is None

    outcome = await engine.submit_message("default", "hello")
    assert isinstance(outcome, Ok)
    assert llm.last_context is not None
    snapshot = await engine.context_snapshot("default")
    assert isinstance(snapshot, Ok)
    assert snapshot.value.recalled_chunks == ("chunk-1", "chunk-2")
    assert snapshot.value.budget == llm.last_context.budget
    assert snapshot.value.requested_at is not None

    assert isinstance(engine.reset_conversation("default"), Ok)
    after_reset = await engine.context_snapshot("default")
    assert isinstance(after_reset, Ok)
    assert after_reset.value.recalled_chunks == ()
    assert after_reset.value.requested_at is None
    assert store.get_context_request("default") == Ok(None)
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_compaction_digest_is_skipped_when_generation_changes(
    tmp_path: Path,
) -> None:
    engine, store, llm, logger, _index = _make_engine(
        tmp_path / "digest-reset", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    store.reset_after_save = True
    llm.compact_result = Ok(
        CompactionOutput(summary="summary", daily_digest="stale digest")
    )
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: llm.compact_calls)
    await asyncio.sleep(0.1)
    daily = list((tmp_path / "digest-reset" / "memory" / "daily").glob("*.md"))
    assert not any("stale digest" in path.read_text(encoding="utf-8") for path in daily)
    assert not any(e.event == "post_turn_compaction_failed" for e in logger.entries)
    await engine.aclose()


def _manual_batch(
    store: Store,
    *,
    conversation_id: str = "default",
    target: str = "notes/manual.md",
    after_text: str = "## Manual\n\n- fact\n",
    request_id: str | None = None,
) -> tuple[str, MemoryBatch]:
    when = datetime(2026, 5, 1, 11, 0, tzinfo=UTC)
    if request_id is None:
        reserved = store.append_messages(
            conversation_id,
            (("user", MessageOrigin.USER, "manual", None),),
            when,
            reserve_memory=True,
        )
        assert isinstance(reserved, Ok)
        request_id = reserved.value[0].message_id
        committed = store.commit_turn(
            conversation_id,
            (("assistant", MessageOrigin.REPLY, "manual", None),),
            now=when,
            memory_request_id=request_id,
        )
        assert isinstance(committed, Ok)
    batch = MemoryBatch(
        f"batch-{request_id}",
        request_id,
        conversation_id,
        when,
        (MemoryBatchFile(0, target, "", after_text),),
        (
            MemoryBatchAudit(
                0,
                target,
                MemoryAuditOp.APPEND,
                "",
                after_text,
                None,
                MemoryProvenance.MANUAL,
                "manual",
            ),
        ),
    )
    assert store.save_memory_batch(batch) == Ok(None)
    return request_id, batch


@pytest.mark.anyio
async def test_engine_start_recovers_batches_and_reports_failures(
    tmp_path: Path,
) -> None:
    root = tmp_path / "recover-fail"
    seed, seed_store, *_ = _make_engine(root)
    assert isinstance(await seed.start(), Ok)
    _manual_batch(seed_store)
    await seed.aclose()

    commit_fault = _FaultStore(
        root / "state.db",
        failures={"commit_memory_batch": AppError(AppErrorKind.STORAGE, "commit bad")},
    )
    commit_engine, *_ = _make_engine(root, store=commit_fault)
    assert_err(
        await commit_engine.start(),
        kind=AppErrorKind.STORAGE,
        message_contains="commit bad",
    )

    prepared_fault = _FaultStore(
        root / "state.db",
        failures={
            "prepared_memory_batches": AppError(AppErrorKind.STORAGE, "prepared bad")
        },
    )
    prepared_engine, *_ = _make_engine(root, store=prepared_fault)
    assert_err(
        await prepared_engine.start(),
        kind=AppErrorKind.STORAGE,
        message_contains="prepared bad",
    )

    sync_engine, _store, _llm, _logger, sync_index = _make_engine(root)
    sync_index.sync_fail_at = 2
    assert_err(
        await sync_engine.start(),
        kind=AppErrorKind.LLM,
        message_contains="sync failed",
    )


@pytest.mark.anyio
async def test_engine_memory_writer_prepared_and_failure_paths(
    tmp_path: Path,
) -> None:
    engine, store, _llm, logger, _index = _make_engine(tmp_path / "writer-fail")
    assert isinstance(await engine.start(), Ok)
    _manual_batch(store, target="notes/failing.md")
    store.fail_on["commit_memory_batch"] = {1}
    assert isinstance(await engine.submit_message("default", "wake"), Ok)
    await _wait_for(
        lambda: any(e.event == "post_turn_memory_failed" for e in logger.entries)
    )
    assert any("commit_memory_batch failed" in e.message for e in logger.entries)
    failing_path = tmp_path / "writer-fail" / "memory" / "notes" / "failing.md"
    assert not failing_path.exists()
    assert isinstance(await engine.submit_message("default", "repair"), Ok)
    await _wait_memory_settled(store)
    assert failing_path.exists()
    await engine.aclose()

    success_engine, success_store, _llm, logger, _index = _make_engine(
        tmp_path / "writer-success"
    )
    assert isinstance(await success_engine.start(), Ok)
    _manual_batch(success_store, target="notes/success.md")
    assert isinstance(await success_engine.submit_message("default", "wake"), Ok)
    await _wait_for(
        lambda: (
            tmp_path / "writer-success" / "memory" / "notes" / "success.md"
        ).exists()
    )
    await _wait_memory_settled(success_store)
    assert not any(e.event == "post_turn_memory_failed" for e in logger.entries)
    await success_engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_request_error_paths_are_logged(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(tmp_path / "request-errors")
    assert isinstance(await engine.start(), Ok)

    store.failures["prepared_memory_batches"] = AppError(
        AppErrorKind.STORAGE, "prepared bad"
    )
    assert isinstance(await engine.submit_message("default", "one"), Ok)
    await _wait_for(lambda: any("prepared bad" in e.message for e in logger.entries))
    store.failures.clear()
    await _wait_memory_settled(store)

    store.failures["get_message"] = AppError(AppErrorKind.STORAGE, "message bad")
    assert isinstance(await engine.submit_message("default", "two"), Ok)
    await _wait_for(lambda: any("message bad" in e.message for e in logger.entries))
    store.failures.clear()

    store.failures["complete_memory_request"] = AppError(
        AppErrorKind.STORAGE, "complete bad"
    )
    llm.extract_result = Ok(MemoryExtractionPlan())
    assert isinstance(await engine.submit_message("default", "three"), Ok)
    await _wait_for(lambda: any("complete bad" in e.message for e in logger.entries))
    store.failures.clear()

    store.failures["save_memory_batch"] = AppError(AppErrorKind.STORAGE, "batch bad")
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    assert isinstance(await engine.submit_message("default", "four"), Ok)
    await _wait_for(lambda: any("batch bad" in e.message for e in logger.entries))
    assert logger.entries[-1].event == "post_turn_memory_failed"
    assert store.list_pending_memory_requests() == Ok(())
    store.failures.clear()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_request_missing_source_messages(tmp_path: Path) -> None:
    engine, store, _llm, logger, _index = _make_engine(tmp_path / "missing-source")
    assert isinstance(await engine.start(), Ok)
    when = datetime(2026, 5, 1, 11, 0, tzinfo=UTC)
    reserved = store.append_messages(
        "default",
        (("user", MessageOrigin.USER, "missing user", None),),
        when,
        reserve_memory=True,
    )
    assert isinstance(reserved, Ok)
    missing_user_id = reserved.value[0].message_id
    committed = store.commit_turn(
        "default",
        (("assistant", MessageOrigin.REPLY, "reply", None),),
        now=when,
        memory_request_id=missing_user_id,
    )
    assert isinstance(committed, Ok)
    assistant_id = committed.value[0].message_id
    with closing(
        sqlite3.connect(tmp_path / "missing-source" / "state.db")
    ) as connection:
        connection.execute(
            "DELETE FROM messages WHERE message_id = ?", (missing_user_id,)
        )
        connection.commit()
    assert isinstance(await engine.submit_message("default", "wake"), Ok)
    await _wait_for(lambda: any("no longer exist" in e.message for e in logger.entries))

    reserved_two = store.append_messages(
        "default",
        (("user", MessageOrigin.USER, "missing assistant", None),),
        when,
        reserve_memory=True,
    )
    assert isinstance(reserved_two, Ok)
    second_request_id = reserved_two.value[0].message_id
    committed_two = store.commit_turn(
        "default",
        (("assistant", MessageOrigin.REPLY, "reply", None),),
        now=when,
        memory_request_id=second_request_id,
    )
    assert isinstance(committed_two, Ok)
    second_id = committed_two.value[0].message_id
    with closing(
        sqlite3.connect(tmp_path / "missing-source" / "state.db")
    ) as connection:
        connection.execute("DELETE FROM messages WHERE message_id = ?", (second_id,))
        connection.commit()
    assert isinstance(await engine.submit_message("default", "wake2"), Ok)
    await _wait_for(
        lambda: sum("no longer exist" in e.message for e in logger.entries) >= 2
    )
    await _wait_memory_settled(store)
    assert store.list_pending_memory_requests() == Ok(())
    del assistant_id
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_prepared_batch_read_error_is_logged(tmp_path: Path) -> None:
    fault = _FaultWorkspace(tmp_path / "batch-read" / "memory")
    engine, store, _llm, logger, _index = _make_engine(
        tmp_path / "batch-read", workspace=fault
    )
    assert isinstance(await engine.start(), Ok)
    _manual_batch(store, target="notes/read-fail.md")
    fault.failures["read_note"] = AppError(AppErrorKind.STORAGE, "note read bad")
    assert isinstance(await engine.submit_message("default", "wake"), Ok)
    await _wait_for(lambda: any("note read bad" in e.message for e in logger.entries))
    assert logger.entries[-1].event == "post_turn_memory_failed"
    assert len(store.list_pending_memory_requests().value) == 2
    fault.failures.clear()
    assert isinstance(await engine.submit_message("default", "retry"), Ok)
    await _wait_memory_settled(store)
    assert (tmp_path / "batch-read" / "memory" / "notes" / "read-fail.md").exists()
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_overbudget_compaction_error_and_reassemble_error(
    tmp_path: Path,
) -> None:
    failed, _store, llm, _logger, _index = _make_engine(
        tmp_path / "overbudget-fail",
        CONTEXT_INPUT_BUDGET_TOKENS="4000",
        COMPACTION_TRIGGER_TOKENS="3000",
        RECALL_TOKEN_BUDGET="100",
    )
    assert isinstance(await failed.start(), Ok)
    assert isinstance(await failed.submit_message("default", "a" * 9000), Ok)
    llm.compact_result = Err(AppError(AppErrorKind.LLM, "compaction boom"))
    assert_err(
        await failed.submit_message("default", "b" * 9000),
        kind=AppErrorKind.LLM,
        message_contains="compaction boom",
    )
    await failed.aclose()

    engine, store, llm, _logger, _index = _make_engine(
        tmp_path / "overbudget-reassemble",
        CONTEXT_INPUT_BUDGET_TOKENS="4000",
        COMPACTION_TRIGGER_TOKENS="3000",
        RECALL_TOKEN_BUDGET="100",
    )
    assert isinstance(await engine.start(), Ok)
    assert isinstance(await engine.submit_message("default", "a" * 9000), Ok)
    await _wait_for(lambda: store.call_counts.get("get_state", 0) >= 2)
    store.fail_on["get_state"] = {5}
    assert_err(
        await engine.submit_message("default", "b" * 9000),
        kind=AppErrorKind.STORAGE,
        message_contains="get_state failed at 5",
    )
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_memory_request_assistant_read_error(tmp_path: Path) -> None:
    engine, store, _llm, logger, _index = _make_engine(tmp_path / "assistant-read")
    assert isinstance(await engine.start(), Ok)
    store.fail_on["get_message"] = {2}
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any("get_message failed" in e.message for e in logger.entries)
    )
    assert store.list_pending_memory_requests() == Ok(())
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_compaction_digest_state_error_is_logged(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(
        tmp_path / "digest-state", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    store.fail_on["get_state"] = {3}
    llm.compact_result = Ok(CompactionOutput(summary="summary", daily_digest="digest"))
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(
        lambda: any("get_state failed" in e.message for e in logger.entries)
    )
    assert [e.event for e in logger.entries if "get_state failed" in e.message] == [
        "post_turn_compaction_failed"
    ]
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_overlapping_post_turn_tasks_forget_only_latest(
    tmp_path: Path,
) -> None:
    engine, _store, llm, _logger, _index = _make_engine(
        tmp_path / "overlap", COMPACTION_TRIGGER_TOKENS="1"
    )
    assert isinstance(await engine.start(), Ok)
    llm.compact_started = asyncio.Event()
    llm.compact_gate = asyncio.Event()
    assert isinstance(await engine.submit_message("default", "first"), Ok)
    await llm.compact_started.wait()
    assert isinstance(await engine.submit_message("default", "second"), Ok)
    first_task = getattr(engine, _POST_TURN_TASKS_NAME)["default"]
    assert isinstance(await engine.submit_message("default", "third"), Ok)
    second_task = getattr(engine, _POST_TURN_TASKS_NAME)["default"]
    assert second_task is not first_task
    llm.compact_gate.set()
    await _wait_for(lambda: first_task.done())
    await _wait_for(lambda: second_task.done())
    assert getattr(engine, _POST_TURN_TASKS_NAME) == {}
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_extraction_reread_standing_failure_is_logged(
    tmp_path: Path,
) -> None:
    fault = _FaultWorkspace(tmp_path / "latest-standing" / "memory")
    engine, store, llm, logger, _index = _make_engine(
        tmp_path / "latest-standing", workspace=fault
    )
    assert isinstance(await engine.start(), Ok)
    llm.extract_result = Ok(
        MemoryExtractionPlan(daily_entries=(DailyExtractionItem(summary="fact"),))
    )
    fault.fail_on_read_standing = 4
    assert isinstance(await engine.submit_message("default", "hello"), Ok)
    await _wait_for(lambda: any("standing failed" in e.message for e in logger.entries))
    assert logger.entries[-1].event == "post_turn_memory_failed"
    assert store.list_pending_memory_requests() == Ok(())
    await engine.aclose()


@pytest.mark.anyio
async def test_engine_release_failure_is_logged(tmp_path: Path) -> None:
    engine, store, llm, logger, _index = _make_engine(tmp_path / "release-fail")
    assert isinstance(await engine.start(), Ok)
    llm.chat_result = Err(AppError(AppErrorKind.LLM, "chat failed"))
    store.failures["release_memory_request"] = AppError(
        AppErrorKind.STORAGE, "release failed"
    )
    assert_err(
        await engine.submit_message("default", "hi"),
        kind=AppErrorKind.LLM,
        message_contains="chat failed",
    )
    await _wait_for(lambda: any("release failed" in e.message for e in logger.entries))
    store.failures.clear()
    await engine.aclose()
