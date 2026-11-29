import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Protocol, assert_never
from uuid import uuid7
from weakref import WeakValueDictionary

from flow_res import Err, Ok, Result, is_err

from my_agents.core.context import (
    MAX_CONTEXT_EVENTS,
    AssembledContext,
    assemble_context,
    plan_compaction,
    stable_prefix_sha256,
)
from my_agents.core.events import sanitize_single_line, validate_envelope
from my_agents.core.memory import (
    append_markdown_section,
    core_memory_char_count,
    daily_rel_path,
    edit_memory_document,
    edit_note_document,
    edit_user_document,
    format_daily_compaction_digest,
    format_daily_demotions,
    format_daily_extraction,
    validate_note_slug,
)
from my_agents.core.types import (
    AppError,
    AppErrorKind,
    ChatMessage,
    CompactionOutput,
    CompactionState,
    ContextRequest,
    ContextSnapshot,
    ConversationState,
    ConversationSummary,
    EventAction,
    EventDecision,
    EventEnvelope,
    EventReceipt,
    EventRecord,
    EventStatus,
    IndexSyncStats,
    MemoryAuditOp,
    MemoryAuditRecord,
    MemoryExtractionPlan,
    MemoryOpAction,
    MemoryProvenance,
    MemoryRequest,
    MemoryRequestStatus,
    MemorySnapshot,
    MessageOrigin,
    ProactiveNotice,
    RankedMemory,
    SecretStr,
    StandingMemory,
    TimelineItem,
    TimelineKind,
    TurnOutcome,
    redact_secrets,
)
from my_agents.shell.embeddings import EmbeddingProvider
from my_agents.shell.llm import ChatReply
from my_agents.shell.logger import IAppLogger, LogEntry, LogLevel
from my_agents.shell.memory_index import MemoryIndex
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.settings import Settings
from my_agents.shell.store import (
    MemoryBatch,
    MemoryBatchAudit,
    MemoryBatchFile,
    MessageEntry,
    Store,
)


class EngineLlm(Protocol):
    async def start(self) -> Result[None, AppError]: ...

    async def aclose(self) -> None: ...

    async def chat(
        self,
        conversation_id: str,
        user_text: str,
        context: AssembledContext,
    ) -> Result[ChatReply, AppError]: ...

    async def evaluate_event(
        self,
        envelope: EventEnvelope,
        stable_prefix: str,
        proactive_preferences_md: str,
    ) -> Result[EventDecision, AppError]: ...

    async def extract_memories(
        self,
        *,
        user_text: str,
        assistant_text: str | None,
        standing: StandingMemory,
        note_index: str,
        now: datetime,
        tz: tzinfo,
        conversation_id: str = "default",
    ) -> Result[MemoryExtractionPlan, AppError]: ...

    async def compact_history(
        self,
        *,
        previous_summary: str,
        messages: Sequence[ChatMessage],
        conversation_id: str = "default",
    ) -> Result[CompactionOutput, AppError]: ...


class ProactiveChannel(Protocol):
    async def deliver(self, notice: ProactiveNotice) -> None: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _BatchWrite:
    file: MemoryBatchFile
    existed: bool


@dataclass(frozen=True, slots=True)
class _TurnInputs:
    standing: StandingMemory
    compaction: CompactionState | None
    history: tuple[ChatMessage, ...]
    state: ConversationState
    events: tuple[EventRecord, ...]
    total_pending: int
    recalled: tuple[RankedMemory, ...]
    assembled: AssembledContext


class CharacterEngine:
    def __init__(
        self,
        store: Store,
        workspace: MemoryWorkspace,
        memory_index: MemoryIndex,
        embeddings: EmbeddingProvider,
        llm: EngineLlm,
        settings: Settings,
        logger: IAppLogger,
        *,
        clock: Callable[[], datetime] | None = None,
        proactive_channel: ProactiveChannel | None = None,
        redactions: Sequence[SecretStr] = (),
    ) -> None:
        self._store = store
        self._workspace = workspace
        self._memory_index = memory_index
        self._embeddings = embeddings
        self._llm = llm
        self._settings = settings
        self._logger = logger
        self._clock = clock or (lambda: datetime.now(UTC))
        self._proactive_channel = proactive_channel
        self._redactions: tuple[SecretStr, ...] = tuple(redactions)
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._subscribers: dict[str, set[asyncio.Queue[TimelineItem | None]]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._post_turn_tasks: dict[str, asyncio.Task[None]] = {}
        self._post_turn_locks: dict[str, asyncio.Lock] = {}
        self._memory_wakeup = asyncio.Event()
        self._memory_writer: asyncio.Task[None] | None = None
        self._memory_commit_lock = asyncio.Lock()
        self._memory_apply_failed = False
        self._memory_recovery_done = False
        self._closing = False
        self._event_semaphore = asyncio.Semaphore(settings.event_max_concurrency)
        self._turn_tasks: set[asyncio.Task[Result[TurnOutcome, AppError]]] = set()

    def _lock_for(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    def _post_turn_lock_for(self, conversation_id: str) -> asyncio.Lock:
        lock = self._post_turn_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._post_turn_locks[conversation_id] = lock
        return lock

    @property
    def logger(self) -> IAppLogger:
        return self._logger

    async def _call_store[T](
        self, operation: Callable[[], Result[T, AppError]]
    ) -> Result[T, AppError]:
        return await asyncio.to_thread(operation)

    def _spawn_event_task(self, envelope: EventEnvelope, received_epoch: int) -> None:
        task = asyncio.create_task(self._process_event(envelope, received_epoch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def start(self) -> Result[None, AppError]:
        initialized = await self._call_store(self._workspace.ensure_initialized)
        if is_err(initialized):
            return initialized
        recovered = await self._recover_memory_batches()
        if is_err(recovered):
            return recovered
        standing = await self._call_store(self._workspace.read_standing)
        if is_err(standing):
            return standing
        started = await self._llm.start()
        if is_err(started):
            return started
        promoted = await self._promote_reserved_memory_requests()
        if is_err(promoted):
            return promoted
        synced = await self._memory_index.sync(
            self._workspace,
            self._embeddings,
            tz=self._settings.tzinfo,
            now=self._clock(),
        )
        if is_err(synced):
            return synced
        self._start_memory_writer()
        pending = await self._call_store(self._store.list_received_events)
        if is_err(pending):
            return pending
        for item in pending.value:
            self._spawn_event_task(item.envelope, item.epoch)
        self._memory_wakeup.set()
        return Ok(None)

    def _publish(self, item: TimelineItem) -> None:
        for queue in tuple(self._subscribers.get(item.conversation_id, set())):
            if queue.full():
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
            else:
                queue.put_nowait(item)

    async def subscribe(self, conversation_id: str) -> AsyncGenerator[TimelineItem]:
        queue: asyncio.Queue[TimelineItem | None] = asyncio.Queue(maxsize=64)
        self._subscribers.setdefault(conversation_id, set()).add(queue)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            group = self._subscribers.get(conversation_id)
            if group is not None:
                group.discard(queue)
                if not group:
                    self._subscribers.pop(conversation_id, None)

    async def _load_state(
        self, conversation_id: str
    ) -> Result[
        tuple[
            StandingMemory,
            CompactionState | None,
            tuple[ChatMessage, ...],
        ],
        AppError,
    ]:
        standing = await self._call_store(self._workspace.read_standing)
        if is_err(standing):
            return standing
        compaction = await self._call_store(
            lambda: self._store.get_compaction(conversation_id)
        )
        if is_err(compaction):
            return compaction
        after = (
            None
            if compaction.value is None
            else compaction.value.compacted_until_message_id
        )
        messages = await self._call_store(
            lambda: self._store.uncompacted_messages(
                conversation_id, after_message_id=after
            )
        )
        if is_err(messages):
            return messages
        return Ok((standing.value, compaction.value, messages.value))

    async def _prepare_turn_inputs(
        self, conversation_id: str, normalized: str, now: datetime
    ) -> Result[_TurnInputs, AppError]:
        async with self._memory_commit_lock:
            synced = await self._memory_index.sync(
                self._workspace,
                self._embeddings,
                tz=self._settings.tzinfo,
                now=now,
            )
            if is_err(synced):
                return synced
            loaded = await self._load_state(conversation_id)
            if is_err(loaded):
                return loaded
            standing, compaction, history = loaded.value
            state = await self._call_store(
                lambda: self._store.get_state(conversation_id)
            )
            if is_err(state):
                return state
            pending_notes = await self._call_store(
                lambda: self._store.list_pending_notes(
                    conversation_id, limit=MAX_CONTEXT_EVENTS
                )
            )
            if is_err(pending_notes):
                return pending_notes
            events, total_pending = pending_notes.value
            access_stats = await self._call_store(self._store.list_memory_access_stats)
            if is_err(access_stats):
                return access_stats
            recalled = await self._memory_index.search_hybrid(
                normalized,
                self._embeddings,
                access_stats.value,
                now=now,
                token_budget=self._settings.recall_token_budget,
                exclude_standing=True,
            )
            if is_err(recalled):
                return recalled
            assembled = assemble_context(
                standing,
                events,
                now=now,
                tz=self._settings.tzinfo,
                budget=self._settings.context_budget,
                history=history,
                compaction=compaction,
                recalled_memories=recalled.value,
                last_user_activity_at=state.value.last_user_activity_at,
                user_message=normalized,
                pending_event_count=total_pending,
            )
            if is_err(assembled):
                return assembled
            return Ok(
                _TurnInputs(
                    standing,
                    compaction,
                    history,
                    state.value,
                    events,
                    total_pending,
                    recalled.value,
                    assembled.value,
                )
            )

    async def submit_message(
        self, conversation_id: str, text: str
    ) -> Result[TurnOutcome, AppError]:
        normalized = text.strip()
        if not normalized:
            return Err(AppError(AppErrorKind.VALIDATION, "Message must not be empty."))
        task = asyncio.create_task(self._submit_message(conversation_id, normalized))
        self._turn_tasks.add(task)
        task.add_done_callback(self._turn_tasks.discard)
        try:
            return await task
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            self._memory_wakeup.set()
            raise

    async def _submit_message(
        self, conversation_id: str, normalized: str
    ) -> Result[TurnOutcome, AppError]:
        async with self._lock_for(conversation_id):
            now = self._clock()
            prepared = await self._prepare_turn_inputs(conversation_id, normalized, now)
            if is_err(prepared):
                if prepared.error.kind is not AppErrorKind.VALIDATION:
                    return prepared
                compacted = await self._compact_turn(
                    conversation_id,
                    now,
                    trigger_tokens=0,
                    target_tokens=0,
                )
                if is_err(compacted):
                    return compacted
                if not compacted.value:
                    return prepared
                prepared = await self._prepare_turn_inputs(
                    conversation_id, normalized, now
                )
                if is_err(prepared):
                    return prepared
            inputs = prepared.value
            bumped = await self._call_store(
                lambda: self._store.bump_epoch(conversation_id, now)
            )
            if is_err(bumped):
                return bumped
            user_entries: tuple[MessageEntry, ...] = (
                ("user", MessageOrigin.USER, normalized, None),
            )
            saved_user = await self._call_store(
                lambda: self._store.append_messages(
                    conversation_id, user_entries, now, reserve_memory=True
                )
            )
            if is_err(saved_user):
                return saved_user
            user_message = saved_user.value[0]
            self._publish(_message_item(user_message))
            committed = False
            try:
                recorded = await self._call_store(
                    lambda: self._store.save_context_request(
                        ContextRequest(
                            conversation_id=conversation_id,
                            request_id=str(uuid7()),
                            epoch=bumped.value.epoch,
                            stable_prefix=inputs.assembled.stable_prefix,
                            rolling_summary=inputs.assembled.rolling_summary,
                            turn_context=inputs.assembled.turn_context,
                            event_section=inputs.assembled.event_section,
                            recalled_chunk_ids=tuple(
                                item.chunk.chunk_id for item in inputs.recalled
                            ),
                            budget=inputs.assembled.budget,
                            omitted_events=inputs.assembled.omitted_events,
                            compacted_until_message_id=(
                                None
                                if inputs.compaction is None
                                else inputs.compaction.compacted_until_message_id
                            ),
                            created_at=now,
                        )
                    )
                )
                if is_err(recorded):
                    return recorded
                reply = await self._llm.chat(
                    conversation_id, normalized, inputs.assembled
                )
                if is_err(reply):
                    return reply
                reply_now = self._clock()
                surfaced = inputs.assembled.rendered_event_ids
                trusted = not surfaced and not reply.value.used_untrusted_context
                reply_entries: tuple[MessageEntry, ...] = (
                    ("assistant", MessageOrigin.REPLY, reply.value.text, None),
                )
                saved_reply = await self._call_store(
                    lambda: self._store.commit_turn(
                        conversation_id,
                        reply_entries,
                        surfaced_event_ids=surfaced,
                        recalled_chunk_keys=tuple(
                            item.chunk.chunk_key for item in inputs.recalled
                        ),
                        now=reply_now,
                        memory_request_id=user_message.message_id,
                        assistant_trusted=trusted,
                    )
                )
                if is_err(saved_reply):
                    return saved_reply
                committed = True
            finally:
                if not committed:
                    await self._release_memory_request(user_message.message_id)
            self._publish(_message_item(saved_reply.value[0]))
            self._memory_wakeup.set()
            task = asyncio.create_task(self._run_post_turn(conversation_id, now))
            self._tasks.add(task)
            self._post_turn_tasks[conversation_id] = task
            task.add_done_callback(
                lambda done: self._forget_post_turn(conversation_id, done)
            )
            return Ok(
                TurnOutcome(
                    conversation_id,
                    reply.value.text,
                    saved_reply.value[0].message_id,
                    surfaced,
                    tuple(item.chunk.chunk_id for item in inputs.recalled),
                )
            )

    async def _release_memory_request(self, request_id: str) -> None:
        released = await self._call_store(
            lambda: self._store.release_memory_request(request_id)
        )
        if is_err(released):
            self._log_post_turn("post_turn_memory_failed", released.error.message)
        self._memory_wakeup.set()

    def _forget_post_turn(self, conversation_id: str, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if self._post_turn_tasks.get(conversation_id) is task:
            self._post_turn_tasks.pop(conversation_id, None)

    async def _run_post_turn(self, conversation_id: str, now: datetime) -> None:
        try:
            compacted = await self._compact_turn(conversation_id, now)
            if is_err(compacted):
                self._log_post_turn(
                    "post_turn_compaction_failed", compacted.error.message
                )
        except Exception as exc:
            self._log_post_turn(
                "post_turn_compaction_failed", f"{type(exc).__name__}: {exc}"
            )

    def _log_post_turn(self, event: str, message: str) -> None:
        self._logger.log(
            LogEntry(
                LogLevel.ERROR,
                event,
                redact_secrets(message, self._redactions),
            )
        )

    def _start_memory_writer(self) -> None:
        if self._memory_writer is not None and not self._memory_writer.done():
            return
        self._memory_writer = asyncio.create_task(self._memory_writer_loop())
        self._tasks.add(self._memory_writer)
        self._memory_writer.add_done_callback(self._tasks.discard)

    async def _memory_writer_loop(self) -> None:
        while not self._closing:
            await self._memory_wakeup.wait()
            self._memory_wakeup.clear()
            while not self._closing:
                pending = await self._call_store(
                    self._store.list_pending_memory_requests
                )
                if is_err(pending):
                    self._log_post_turn(
                        "post_turn_memory_failed", pending.error.message
                    )
                    break
                if not pending.value:
                    break
                request = pending.value[0]
                # A later completion must not overtake an earlier user statement:
                # stay on the oldest reservation even if it still waits for its reply.
                if request.status is MemoryRequestStatus.RESERVED:
                    break
                if await self._process_memory_request(request):
                    break

    async def _process_memory_request(self, request: MemoryRequest) -> bool:
        prepared = await self._call_store(
            lambda: self._store.prepared_memory_batches(request_id=request.request_id)
        )
        if is_err(prepared):
            await self._fail_memory_request(request, prepared.error.message)
            return False
        if prepared.value:
            for batch in prepared.value:
                applied = await self._apply_memory_batch(batch)
                if is_err(applied):
                    self._log_post_turn(
                        "post_turn_memory_failed", applied.error.message
                    )
                    return True
            return False
        try:
            completed = await self._extract_and_apply(request)
        except Exception as exc:
            await self._fail_memory_request(request, f"{type(exc).__name__}: {exc}")
            return False
        if is_err(completed):
            if self._memory_apply_failed:
                self._memory_apply_failed = False
                self._log_post_turn("post_turn_memory_failed", completed.error.message)
                return True
            await self._fail_memory_request(request, completed.error.message)
        return False

    async def _extract_and_apply(
        self, request: MemoryRequest
    ) -> Result[bool, AppError]:
        user_message = await self._call_store(
            lambda: self._store.get_message(request.user_message_id)
        )
        if is_err(user_message):
            return user_message
        assistant_message: ChatMessage | None = None
        assistant_message_id = request.assistant_message_id
        if assistant_message_id is not None:
            loaded_assistant = await self._call_store(
                lambda: self._store.get_message(assistant_message_id)
            )
            if is_err(loaded_assistant):
                return loaded_assistant
            assistant_message = loaded_assistant.value
        if user_message.value is None or (
            request.assistant_message_id is not None and assistant_message is None
        ):
            return Err(
                AppError(
                    AppErrorKind.NOT_FOUND,
                    "Memory request source messages no longer exist.",
                )
            )
        standing = await self._call_store(self._workspace.read_standing)
        if is_err(standing):
            return standing
        listed = await self._call_store(lambda: self._workspace.list_files("notes/"))
        if is_err(listed):
            return listed
        note_index = "\n".join(
            f"- {rel_path} ({size_bytes} bytes)"
            + (f": {', '.join(headings)}" if headings else "")
            for rel_path, size_bytes, headings in listed.value
        )
        tainted = (
            bool(request.surfaced_event_ids)
            or assistant_message is None
            or not assistant_message.trusted
        )
        provenance = (
            MemoryProvenance.USER_ONLY_TAINTED_TURN
            if tainted
            else MemoryProvenance.USER_TURN
        )
        plan = await self._llm.extract_memories(
            user_text=user_message.value.content,
            assistant_text=(
                None
                if tainted or assistant_message is None
                else assistant_message.content
            ),
            standing=standing.value,
            note_index=note_index,
            now=request.requested_at,
            tz=self._settings.tzinfo,
            conversation_id=request.conversation_id,
        )
        if is_err(plan):
            return plan
        async with self._memory_commit_lock:
            latest = await self._call_store(self._workspace.read_standing)
            if is_err(latest):
                return latest
            batch = await self._build_extraction_batch(
                request,
                plan.value,
                latest.value,
                (
                    user_message.value.message_id
                    if assistant_message is None
                    else assistant_message.message_id
                ),
                provenance,
                request.requested_at,
            )
            if is_err(batch):
                return batch
            prepared_batch = batch.value
            if prepared_batch is None:
                completed = await self._call_store(
                    lambda: self._store.complete_memory_request(
                        request.request_id, self._clock()
                    )
                )
                if is_err(completed):
                    return completed
                return Ok(False)
            saved = await self._call_store(
                lambda: self._store.save_memory_batch(prepared_batch)
            )
            if is_err(saved):
                return saved
            applied = await self._apply_memory_batch_locked(prepared_batch)
            if is_err(applied):
                self._memory_apply_failed = True
                return applied
        synced = await self._memory_index.sync(
            self._workspace,
            self._embeddings,
            tz=self._settings.tzinfo,
            now=self._clock(),
        )
        if is_err(synced):
            return synced
        return Ok(True)

    async def _fail_memory_request(self, request: MemoryRequest, message: str) -> None:
        self._log_post_turn("post_turn_memory_failed", message)
        await self._call_store(
            lambda: self._store.fail_memory_request(
                request.request_id, message, self._clock()
            )
        )

    async def _build_extraction_batch(
        self,
        request: MemoryRequest,
        plan: MemoryExtractionPlan,
        standing: StandingMemory,
        source_message_id: str,
        provenance: MemoryProvenance,
        now: datetime,
    ) -> Result[MemoryBatch | None, AppError]:
        tz = self._settings.tzinfo
        updates: dict[str, str] = {}
        file_before: dict[str, str] = {}
        audit_files: list[
            tuple[str, MemoryAuditOp, str, str, str | None, MemoryProvenance, str]
        ] = []

        memory_md = standing.memory_md
        demoted: tuple[str, ...] = ()
        if plan.core_ops or plan.demotions:
            edited = edit_memory_document(
                standing.memory_md,
                plan.core_ops,
                demotions=plan.demotions,
                user_md=standing.user_md,
                max_chars=self._settings.core_memory_max_chars,
            )
            if is_err(edited):
                return edited
            memory_md, demoted = edited.value
            updates["MEMORY.md"] = memory_md
            file_before["MEMORY.md"] = standing.memory_md
            audit_files.append(
                (
                    "MEMORY.md",
                    MemoryAuditOp.REWRITE,
                    standing.memory_md,
                    memory_md,
                    source_message_id,
                    provenance,
                    "post-turn core memory extraction",
                )
            )
            for demotion, rendered in zip(plan.demotions, demoted, strict=True):
                audit_files.append(
                    (
                        "MEMORY.md",
                        MemoryAuditOp.DEMOTE,
                        demotion.old_text,
                        rendered,
                        source_message_id,
                        provenance,
                        demotion.reason,
                    )
                )

        if plan.user_ops:
            edited_user = edit_user_document(
                standing.user_md,
                plan.user_ops,
                memory_md=memory_md,
                max_chars=self._settings.core_memory_max_chars,
            )
            if is_err(edited_user):
                return edited_user
            updates["USER.md"] = edited_user.value
            file_before["USER.md"] = standing.user_md
            audit_files.append(
                (
                    "USER.md",
                    MemoryAuditOp.REWRITE,
                    standing.user_md,
                    edited_user.value,
                    source_message_id,
                    provenance,
                    "post-turn user memory extraction",
                )
            )

        daily_sections: list[str] = []
        if demoted:
            daily_sections.append(format_daily_demotions(demoted, now=now, tz=tz))
        if plan.daily_entries:
            daily_sections.append(
                format_daily_extraction(
                    plan.daily_entries,
                    now=now,
                    tz=tz,
                    source_message_ids=(source_message_id,),
                    provenance=provenance,
                )
            )
        rendered_daily = "\n".join(section for section in daily_sections if section)
        if rendered_daily:
            rel_path = daily_rel_path(now, tz)
            existing = await self._call_store(
                lambda rel_path=rel_path: self._workspace.read_optional(rel_path)
            )
            if is_err(existing):
                return existing
            updated_daily = append_markdown_section(existing.value, rendered_daily)
            updates[rel_path] = updated_daily
            file_before[rel_path] = existing.value
            audit_files.append(
                (
                    rel_path,
                    MemoryAuditOp.APPEND,
                    existing.value,
                    updated_daily,
                    source_message_id,
                    provenance,
                    "post-turn daily extraction",
                )
            )

        note_texts: dict[str, str] = {}
        for op in plan.note_ops:
            slug = validate_note_slug(op.slug)
            if is_err(slug):
                return slug
            rel_path = f"notes/{slug.value}.md"
            if rel_path in note_texts:
                existing_text = note_texts[rel_path]
            else:
                existing_note = await self._call_store(
                    lambda rel_path=rel_path: self._workspace.read_optional(rel_path)
                )
                if is_err(existing_note):
                    return existing_note
                existing_text = existing_note.value
                file_before[rel_path] = existing_text
            edited_note = edit_note_document(existing_text, op)
            if is_err(edited_note):
                return edited_note
            note_texts[rel_path] = edited_note.value
            updates[rel_path] = edited_note.value
            audit_files.append(
                (
                    rel_path,
                    _audit_op(op.action),
                    existing_text,
                    edited_note.value,
                    source_message_id,
                    provenance,
                    op.reason,
                )
            )

        if not updates:
            return Ok(None)
        batch_id = str(uuid7())
        files = tuple(
            MemoryBatchFile(
                sequence,
                rel_path,
                file_before[rel_path],
                content,
            )
            for sequence, (rel_path, content) in enumerate(updates.items())
        )
        audits = tuple(
            MemoryBatchAudit(
                sequence,
                target_path,
                op,
                before_text,
                after_text,
                source_turn_id,
                file_provenance,
                reason,
            )
            for sequence, (
                target_path,
                op,
                before_text,
                after_text,
                source_turn_id,
                file_provenance,
                reason,
            ) in enumerate(audit_files)
        )
        return Ok(
            MemoryBatch(
                batch_id,
                request.request_id,
                request.conversation_id,
                now,
                files,
                audits,
            )
        )

    async def _apply_memory_batch(self, batch: MemoryBatch) -> Result[None, AppError]:
        async with self._memory_commit_lock:
            return await self._apply_memory_batch_locked(batch)

    async def _apply_memory_batch_locked(
        self, batch: MemoryBatch
    ) -> Result[None, AppError]:
        planned: list[_BatchWrite] = []
        for file in batch.files:
            snapshot = await self._call_store(
                lambda file=file: self._workspace.read_snapshot(file.rel_path)
            )
            if is_err(snapshot):
                return snapshot
            existed, current = snapshot.value
            if current == file.after_text:
                continue
            planned.append(_BatchWrite(file, existed))
        if planned:
            written = await self._call_store(
                lambda: self._workspace.write_files_atomic(
                    tuple(
                        (item.file.rel_path, item.file.after_text) for item in planned
                    )
                )
            )
            if is_err(written):
                return await self._restore_memory_batch(planned, written.error)
        committed = await self._call_store(
            lambda: self._store.commit_memory_batch(batch, self._clock())
        )
        if is_err(committed):
            return await self._restore_memory_batch(planned, committed.error)
        return Ok(None)

    async def _restore_memory_batch(
        self, planned: Sequence[_BatchWrite], failure: AppError
    ) -> Result[None, AppError]:
        restores: list[tuple[str, str]] = []
        removals: list[str] = []
        for item in planned:
            snapshot = await self._call_store(
                lambda item=item: self._workspace.read_snapshot(item.file.rel_path)
            )
            if is_err(snapshot):
                return self._block_memory(failure, snapshot.error)
            _, current = snapshot.value
            if current != item.file.after_text:
                continue
            if item.existed:
                restores.append((item.file.rel_path, item.file.before_text))
            else:
                removals.append(item.file.rel_path)
        if restores:
            restored = await self._call_store(
                lambda: self._workspace.write_files_atomic(tuple(restores))
            )
            if is_err(restored):
                return self._block_memory(failure, restored.error)
        if removals:
            removed = await self._call_store(
                lambda: self._workspace.remove_files(tuple(removals))
            )
            if is_err(removed):
                return self._block_memory(failure, removed.error)
        return Err(failure)

    def _block_memory(
        self, failure: AppError, rollback: AppError
    ) -> Result[None, AppError]:
        blocked = AppError(
            AppErrorKind.STORAGE,
            f"{failure.message}; memory rollback failed: {rollback.message}",
        )
        self._workspace.block_reads(blocked)
        return Err(blocked)

    async def _recover_memory_batches(self) -> Result[None, AppError]:
        self._workspace.clear_block()
        batches = await self._call_store(self._store.prepared_memory_batches)
        if is_err(batches):
            return batches
        for batch in batches.value:
            applied = await self._apply_memory_batch(batch)
            if is_err(applied):
                return applied
        if batches.value:
            synced = await self._memory_index.sync(
                self._workspace,
                self._embeddings,
                tz=self._settings.tzinfo,
                now=self._clock(),
            )
            if is_err(synced):
                return synced
        return Ok(None)

    async def _promote_reserved_memory_requests(self) -> Result[None, AppError]:
        if self._memory_recovery_done:
            return Ok(None)
        promoted = await self._call_store(self._store.promote_reserved_memory_requests)
        if is_err(promoted):
            return promoted
        self._memory_recovery_done = True
        return Ok(None)

    async def _compact_turn(
        self,
        conversation_id: str,
        now: datetime,
        *,
        trigger_tokens: int | None = None,
        target_tokens: int | None = None,
    ) -> Result[bool, AppError]:
        async with self._post_turn_lock_for(conversation_id):
            compaction = await self._call_store(
                lambda: self._store.get_compaction(conversation_id)
            )
            if is_err(compaction):
                return compaction
            state = await self._call_store(
                lambda: self._store.get_state(conversation_id)
            )
            if is_err(state):
                return state
            after = (
                None
                if compaction.value is None
                else compaction.value.compacted_until_message_id
            )
            messages = await self._call_store(
                lambda: self._store.uncompacted_messages(
                    conversation_id, after_message_id=after
                )
            )
            if is_err(messages):
                return messages
            plan = plan_compaction(
                messages.value,
                trigger_tokens=(
                    self._settings.compaction_trigger_tokens
                    if trigger_tokens is None
                    else trigger_tokens
                ),
                target_tokens=target_tokens,
            )
            if plan is None:
                return Ok(False)
            older, until_id = plan
            output = await self._llm.compact_history(
                previous_summary=""
                if compaction.value is None
                else compaction.value.summary_text,
                messages=older,
                conversation_id=conversation_id,
            )
            if is_err(output):
                return output
            previous_count = (
                0
                if compaction.value is None
                else compaction.value.compacted_message_count
            )
            trusted = all(message.trusted for message in older)
            saved = await self._call_store(
                lambda: self._store.save_compaction(
                    CompactionState(
                        conversation_id,
                        output.value.summary,
                        until_id,
                        previous_count + len(older),
                        now,
                        epoch=state.value.epoch,
                        trusted=trusted,
                    ),
                    expected=compaction.value,
                    expected_epoch=state.value.epoch,
                )
            )
            if is_err(saved):
                if saved.error.kind is AppErrorKind.CONFLICT:
                    return Ok(False)
                return saved
            digest = output.value.daily_digest.strip()
            if not digest:
                return Ok(True)
            async with self._memory_commit_lock:
                current = await self._call_store(
                    lambda: self._store.get_state(conversation_id)
                )
                if is_err(current):
                    return current
                if current.value.epoch != state.value.epoch:
                    return Ok(True)
                tz = self._settings.tzinfo
                rel_path = daily_rel_path(now, tz)
                existing = await self._call_store(
                    lambda rel_path=rel_path: self._workspace.read_optional(rel_path)
                )
                if is_err(existing):
                    return existing
                section = format_daily_compaction_digest(
                    digest,
                    now=now,
                    tz=tz,
                    conversation_id=conversation_id,
                    trusted=trusted,
                )
                updated = append_markdown_section(existing.value, section)
                written = await self._call_store(
                    lambda: self._workspace.write_files_atomic(((rel_path, updated),))
                )
                if is_err(written):
                    return written
            appended = await self._call_store(
                lambda: self._store.append_memory_audit(
                    (
                        _audit_record(
                            rel_path,
                            MemoryAuditOp.APPEND,
                            existing.value,
                            updated,
                            None,
                            MemoryProvenance.COMPACTION,
                            now,
                            "post-turn compaction digest",
                        ),
                    )
                )
            )
            if is_err(appended):
                return appended
            synced = await self._memory_index.sync(
                self._workspace,
                self._embeddings,
                tz=self._settings.tzinfo,
                now=now,
            )
            if is_err(synced):
                return synced
            return Ok(True)

    async def ingest_event(
        self, conversation_id: str, raw: dict[str, object]
    ) -> Result[EventReceipt, AppError]:
        now = self._clock()
        validated = validate_envelope(
            raw,
            conversation_id=conversation_id,
            event_id=str(uuid7()),
            now=now,
        )
        if is_err(validated):
            return validated
        envelope = validated.value
        ensured = await self._call_store(
            lambda: self._store.ensure_conversation(conversation_id, now)
        )
        if is_err(ensured):
            return ensured
        inserted = await self._call_store(
            lambda: self._store.insert_event(
                EventRecord(
                    envelope.event_id,
                    conversation_id,
                    envelope.idempotency_key,
                    envelope.name,
                    envelope.source,
                    envelope.occurred_at,
                    now,
                    EventStatus.RECEIVED,
                    EventAction.IGNORE,
                    "",
                    "",
                    envelope.payload_json,
                    "",
                    None,
                )
            )
        )
        if is_err(inserted):
            return inserted
        if inserted.value.event_id != envelope.event_id:
            return Ok(
                EventReceipt(inserted.value.event_id, True, inserted.value.status)
            )
        task = asyncio.create_task(self._process_event(envelope, ensured.value.epoch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return Ok(EventReceipt(envelope.event_id, False, EventStatus.RECEIVED))

    async def _process_event(
        self, envelope: EventEnvelope, received_epoch: int
    ) -> None:
        async with self._event_semaphore:
            try:
                standing = await self._call_store(self._workspace.read_standing)
                if is_err(standing):
                    await self._fail(envelope, standing.error.message)
                    return
                assembled = assemble_context(
                    standing.value,
                    (),
                    now=self._clock(),
                    tz=self._settings.tzinfo,
                    budget=self._settings.context_budget,
                )
                if is_err(assembled):
                    await self._fail(envelope, assembled.error.message)
                    return
                decision = await self._llm.evaluate_event(
                    envelope,
                    assembled.value.stable_prefix,
                    standing.value.proactive_preferences_md,
                )
                if is_err(decision):
                    await self._fail(envelope, decision.error.message)
                    return
                notice: ProactiveNotice | None = None
                async with self._lock_for(envelope.conversation_id):
                    now = self._clock()
                    committed = await self._call_store(
                        lambda: self._store.finalize_event(
                            envelope.conversation_id,
                            envelope.event_id,
                            decision.value,
                            received_epoch=received_epoch,
                            now=now,
                            policy=self._settings.proactive_policy,
                        )
                    )
                    if is_err(committed):
                        await self._fail(envelope, committed.error.message)
                        return
                    result = committed.value
                    if (
                        result.action is EventAction.SPEAK
                        and result.message is not None
                    ):
                        self._publish(_message_item(result.message))
                        notice = ProactiveNotice(
                            conversation_id=envelope.conversation_id,
                            speaker_name=standing.value.soul.name,
                            content=result.message.content,
                            event_id=envelope.event_id,
                            created_at=result.message.created_at,
                        )
                    else:
                        self._publish(_event_item(result.record))
                if notice is not None and self._proactive_channel is not None:
                    try:
                        await self._proactive_channel.deliver(notice)
                    except Exception as exc:
                        self._logger.log(
                            LogEntry(
                                LogLevel.ERROR,
                                "proactive_delivery_failed",
                                redact_secrets(
                                    f"{type(exc).__name__}: {exc}", self._redactions
                                ),
                                "PROACTIVE_DELIVERY_FAILED",
                            )
                        )
            except Exception as exc:
                await self._fail(envelope, f"{type(exc).__name__}: {exc}")

    async def _fail(self, envelope: EventEnvelope, reason: str) -> None:
        message = sanitize_single_line(redact_secrets(reason, self._redactions))[:500]
        failed = await self._call_store(
            lambda: self._store.fail_event(
                envelope.conversation_id, envelope.event_id, message
            )
        )
        self._logger.log(
            LogEntry(LogLevel.ERROR, "event_worker_failed", message, "EVENT_FAILED")
        )
        if is_err(failed):
            return
        self._publish(_event_item(failed.value))

    def get_timeline(
        self,
        conversation_id: str,
        *,
        limit: int = 50,
        after_id: str | None = None,
    ) -> Result[tuple[TimelineItem, ...], AppError]:
        return self._store.list_timeline(
            conversation_id, limit=limit, after_id=after_id
        )

    def list_conversations(
        self, *, limit: int = 100
    ) -> Result[tuple[ConversationSummary, ...], AppError]:
        return self._store.list_conversations(limit=limit)

    def get_event(self, event_id: str) -> Result[EventRecord | None, AppError]:
        return self._store.get_event(event_id)

    def get_memory_snapshot(self) -> Result[MemorySnapshot, AppError]:
        standing = self._workspace.read_standing()
        if is_err(standing):
            return standing
        stats = self._memory_index.stats()
        if is_err(stats):
            return stats
        indexed_files, indexed_chunks = stats.value
        return Ok(
            MemorySnapshot(
                soul_name=standing.value.soul.name,
                user_md=standing.value.user_md,
                memory_md=standing.value.memory_md,
                proactive_preferences_md=standing.value.proactive_preferences_md,
                core_chars=core_memory_char_count(
                    standing.value.user_md, standing.value.memory_md
                ),
                core_max_chars=self._settings.core_memory_max_chars,
                indexed_files=indexed_files,
                indexed_chunks=indexed_chunks,
                embedding_model=self._embeddings.model,
            )
        )

    async def reindex_memory(self) -> Result[IndexSyncStats, AppError]:
        return await self._memory_index.rebuild(
            self._workspace,
            self._embeddings,
            tz=self._settings.tzinfo,
            now=self._clock(),
        )

    def list_memory_audit(
        self, *, limit: int = 50
    ) -> Result[tuple[MemoryAuditRecord, ...], AppError]:
        return self._store.list_memory_audit(limit=limit)

    async def context_snapshot(
        self, conversation_id: str
    ) -> Result[ContextSnapshot, AppError]:
        state = await self._call_store(lambda: self._store.get_state(conversation_id))
        if is_err(state):
            return state
        recorded = await self._call_store(
            lambda: self._store.get_context_request(conversation_id)
        )
        if is_err(recorded):
            return recorded
        counts = await self._call_store(lambda: self._store.counts(conversation_id))
        if is_err(counts):
            return counts
        if recorded.value is not None and recorded.value.epoch == state.value.epoch:
            request = recorded.value
            return Ok(
                ContextSnapshot(
                    conversation_id=conversation_id,
                    epoch=state.value.epoch,
                    stable_prefix=request.stable_prefix,
                    stable_prefix_sha256=stable_prefix_sha256(request.stable_prefix),
                    rolling_summary=request.rolling_summary,
                    compacted_until_message_id=request.compacted_until_message_id,
                    turn_context=request.turn_context,
                    event_section=request.event_section,
                    recalled_chunks=request.recalled_chunk_ids,
                    budget=request.budget,
                    omitted_events=request.omitted_events,
                    counts=counts.value,
                    requested_at=request.created_at,
                )
            )
        async with self._memory_commit_lock:
            loaded = await self._load_state(conversation_id)
            if is_err(loaded):
                return loaded
            standing, compaction, history = loaded.value
            pending_notes = await self._call_store(
                lambda: self._store.list_pending_notes(
                    conversation_id, limit=MAX_CONTEXT_EVENTS
                )
            )
            if is_err(pending_notes):
                return pending_notes
            events, total_pending = pending_notes.value
            assembled = assemble_context(
                standing,
                events,
                now=self._clock(),
                tz=self._settings.tzinfo,
                budget=self._settings.context_budget,
                history=history,
                compaction=compaction,
                last_user_activity_at=state.value.last_user_activity_at,
                pending_event_count=total_pending,
            )
            if is_err(assembled):
                return assembled
        context = assembled.value
        return Ok(
            ContextSnapshot(
                conversation_id=conversation_id,
                epoch=state.value.epoch,
                stable_prefix=context.stable_prefix,
                stable_prefix_sha256=stable_prefix_sha256(context.stable_prefix),
                rolling_summary=context.rolling_summary,
                compacted_until_message_id=(
                    None
                    if compaction is None
                    else compaction.compacted_until_message_id
                ),
                turn_context=context.turn_context,
                event_section=context.event_section,
                recalled_chunks=(),
                budget=context.budget,
                omitted_events=context.omitted_events,
                counts=counts.value,
                requested_at=None,
            )
        )

    def reset_conversation(self, conversation_id: str) -> Result[int, AppError]:
        return self._store.reset_conversation(conversation_id)

    async def aclose(self) -> None:
        self._closing = True
        self._memory_wakeup.set()
        await asyncio.sleep(0)
        loop = asyncio.get_running_loop()
        tasks: tuple[
            asyncio.Task[None] | asyncio.Task[Result[TurnOutcome, AppError]], ...
        ] = (*self._tasks, *self._turn_tasks)
        local: list[
            asyncio.Task[None] | asyncio.Task[Result[TurnOutcome, AppError]]
        ] = []
        for task in tasks:
            if task.get_loop() is loop:
                local.append(task)
                task.cancel()
                continue
            with suppress(RuntimeError):
                task.cancel()
        if local:
            await asyncio.gather(*local, return_exceptions=True)
        self._tasks.clear()
        self._turn_tasks.clear()
        self._post_turn_tasks.clear()
        self._post_turn_locks.clear()
        self._memory_writer = None
        for group in self._subscribers.values():
            for queue in group:
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
        self._subscribers.clear()
        await self._llm.aclose()
        await self._embeddings.aclose()
        if self._proactive_channel is not None:
            await self._proactive_channel.aclose()


def _audit_op(action: MemoryOpAction) -> MemoryAuditOp:
    match action:
        case "append":
            return MemoryAuditOp.APPEND
        case "replace":
            return MemoryAuditOp.REPLACE
        case "rewrite":
            return MemoryAuditOp.REWRITE
        case "delete":
            return MemoryAuditOp.DELETE
        case _:
            assert_never(action)


def _audit_record(
    target_path: str,
    op: MemoryAuditOp,
    before_text: str,
    after_text: str,
    source_turn_id: str | None,
    provenance: MemoryProvenance,
    now: datetime,
    reason: str,
) -> MemoryAuditRecord:
    return MemoryAuditRecord(
        revision_id=str(uuid7()),
        target_path=target_path,
        op=op,
        before_text=before_text,
        after_text=after_text,
        source_turn_id=source_turn_id,
        provenance=provenance,
        reason=reason,
        created_at=now,
    )


def _message_item(message: ChatMessage) -> TimelineItem:
    return TimelineItem(
        kind=TimelineKind.TURN,
        conversation_id=message.conversation_id,
        content=message.content,
        created_at=message.created_at,
        item_id=message.message_id,
        event_id=message.source_event_id,
        origin=message.origin,
    )


def _event_item(event: EventRecord) -> TimelineItem:
    match event.status:
        case EventStatus.FAILED:
            kind, content = TimelineKind.EVENT_FAILED, event.failure_reason
        case EventStatus.RECEIVED | EventStatus.COMPLETED:
            kind, content = TimelineKind.EVENT, event.note or event.name
        case _:
            assert_never(event.status)
    return TimelineItem(
        kind=kind,
        conversation_id=event.conversation_id,
        content=content,
        created_at=event.received_at,
        item_id=event.event_id,
        event_id=event.event_id,
    )
