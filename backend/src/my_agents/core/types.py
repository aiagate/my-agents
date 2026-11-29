__all__ = [
    "AppError",
    "AppErrorKind",
    "AssembledContext",
    "ChatMessage",
    "CompactionOutput",
    "CompactionState",
    "ContextBudget",
    "ContextBudgetReport",
    "ContextRequest",
    "ContextSnapshot",
    "ConversationCounts",
    "ConversationState",
    "ConversationSummary",
    "CoreDemotion",
    "CoreMemoryOp",
    "DailyExtractionItem",
    "EventAction",
    "EventDecision",
    "EventEnvelope",
    "EventReceipt",
    "EventRecord",
    "EventStatus",
    "IndexSyncStats",
    "MemoryAccessStat",
    "MemoryAuditOp",
    "MemoryAuditRecord",
    "MemoryBlock",
    "MemoryChunk",
    "MemoryExtractionPlan",
    "MemoryKind",
    "MemoryOpAction",
    "MemoryProvenance",
    "MemoryRequest",
    "MemoryRequestStatus",
    "MemorySnapshot",
    "MessageOrigin",
    "NormalizedHistory",
    "NormalizedTurn",
    "NoteUpdateOp",
    "PolicyOutcome",
    "ProactiveNotice",
    "ProactivePolicy",
    "RankedMemory",
    "Role",
    "SecretStr",
    "SoulDocument",
    "StandingMemory",
    "TimelineItem",
    "TimelineKind",
    "TurnOutcome",
    "UserMemoryOp",
    "redact_secrets",
]

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, tzinfo
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr


class AppErrorKind(StrEnum):
    VALIDATION = "validation"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    STORAGE = "storage"
    LLM = "llm"


@dataclass(frozen=True, slots=True)
class AppError:
    kind: AppErrorKind
    message: str


type Role = Literal["user", "assistant"]


class MessageOrigin(StrEnum):
    USER = "user"
    REPLY = "reply"
    PROACTIVE = "proactive"


class MemoryBlock(StrEnum):
    FACTS = "Facts"
    PREFERENCES = "Preferences"
    COMMITMENTS = "Commitments"


class MemoryKind(StrEnum):
    STANDING = "standing"
    DAILY = "daily"
    NOTE = "note"


type MemoryOpAction = Literal["append", "replace", "rewrite", "delete"]


class MemoryAuditOp(StrEnum):
    APPEND = "append"
    REPLACE = "replace"
    REWRITE = "rewrite"
    DELETE = "delete"
    DEMOTE = "demote"
    UPSERT_NOTE = "upsert_note"


class MemoryProvenance(StrEnum):
    USER_TURN = "user_turn"
    USER_ONLY_TAINTED_TURN = "user_only_tainted_turn"
    COMPACTION = "compaction"
    MANUAL = "manual"


class MemoryRequestStatus(StrEnum):
    RESERVED = "reserved"
    READY = "ready"
    APPLIED = "applied"
    FAILED = "failed"


class EventAction(StrEnum):
    SPEAK = "speak"
    NOTE = "note"
    IGNORE = "ignore"


class EventStatus(StrEnum):
    RECEIVED = "received"
    COMPLETED = "completed"
    FAILED = "failed"


class TimelineKind(StrEnum):
    TURN = "turn"
    EVENT = "event"
    EVENT_FAILED = "event_failed"


@dataclass(frozen=True, slots=True)
class SoulDocument:
    name: str
    body: str


@dataclass(frozen=True, slots=True)
class StandingMemory:
    soul: SoulDocument
    user_md: str = ""
    memory_md: str = ""
    proactive_preferences_md: str = ""


@dataclass(frozen=True, slots=True)
class MemoryChunk:
    chunk_id: str
    chunk_key: str
    rel_path: str
    kind: MemoryKind
    heading: str
    start_line: int
    end_line: int
    content: str
    tags: tuple[str, ...]
    occurred_at: AwareDatetime | None
    importance: float
    chunk_sha256: str


@dataclass(frozen=True, slots=True)
class MemoryAccessStat:
    chunk_key: str
    access_count: int
    last_accessed_at: AwareDatetime


@dataclass(frozen=True, slots=True)
class RankedMemory:
    chunk: MemoryChunk
    score: float


@dataclass(frozen=True, slots=True)
class MemoryAuditRecord:
    revision_id: str
    target_path: str
    op: MemoryAuditOp
    before_text: str
    after_text: str
    source_turn_id: str | None
    provenance: MemoryProvenance
    reason: str
    created_at: AwareDatetime


@dataclass(frozen=True, slots=True)
class CompactionState:
    conversation_id: str
    summary_text: str
    compacted_until_message_id: str
    compacted_message_count: int
    updated_at: AwareDatetime
    epoch: int = 0
    trusted: bool = True


@dataclass(frozen=True, slots=True)
class MemoryRequest:
    request_id: str
    conversation_id: str
    user_message_id: str
    assistant_message_id: str | None
    surfaced_event_ids: tuple[str, ...]
    status: MemoryRequestStatus
    requested_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    failure_reason: str = ""


@dataclass(frozen=True, slots=True)
class ContextBudget:
    input_budget_tokens: int
    compaction_trigger_tokens: int
    recall_token_budget: int
    core_memory_max_chars: int


@dataclass(frozen=True, slots=True)
class ContextBudgetReport:
    stable_tokens: int
    summary_tokens: int
    history_tokens: int
    turn_context_tokens: int
    user_message_tokens: int
    total_tokens: int
    budget_tokens: int


@dataclass(frozen=True, slots=True)
class NormalizedTurn:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class NormalizedHistory:
    turns: tuple[NormalizedTurn, ...]
    leading_assistant_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AssembledContext:
    stable_prefix: str
    rolling_summary: str
    normalized_history: NormalizedHistory
    turn_context: str
    event_section: str
    recalled_memories: tuple[RankedMemory, ...]
    omitted_events: int
    rendered_event_ids: tuple[str, ...] = ()
    pending_event_count: int = 0
    budget: ContextBudgetReport = ContextBudgetReport(0, 0, 0, 0, 0, 0, 0)
    rolling_summary_trusted: bool = True


@dataclass(frozen=True, slots=True)
class ContextRequest:
    conversation_id: str
    request_id: str
    epoch: int
    stable_prefix: str
    rolling_summary: str
    turn_context: str
    event_section: str
    recalled_chunk_ids: tuple[str, ...]
    budget: ContextBudgetReport
    omitted_events: int
    compacted_until_message_id: str | None
    created_at: AwareDatetime


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    conversation_id: str
    epoch: int
    stable_prefix: str
    stable_prefix_sha256: str
    rolling_summary: str
    compacted_until_message_id: str | None
    turn_context: str
    event_section: str
    recalled_chunks: tuple[str, ...]
    budget: ContextBudgetReport
    omitted_events: int
    counts: ConversationCounts
    requested_at: AwareDatetime | None = None


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    soul_name: str
    user_md: str
    memory_md: str
    proactive_preferences_md: str
    core_chars: int
    core_max_chars: int
    indexed_files: int
    indexed_chunks: int
    embedding_model: str


@dataclass(frozen=True, slots=True)
class IndexSyncStats:
    indexed_files: int
    indexed_chunks: int
    embedded_chunks: int


@dataclass(frozen=True, slots=True)
class ConversationState:
    conversation_id: str
    epoch: int = 0
    last_user_activity_at: AwareDatetime | None = None
    proactive_count_today: int = 0
    proactive_day: str = ""


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    conversation_id: str
    epoch: int
    created_at: AwareDatetime
    updated_at: AwareDatetime
    message_count: int
    event_count: int
    last_message_preview: str = ""
    last_message_origin: MessageOrigin | None = None


@dataclass(frozen=True, slots=True)
class ChatMessage:
    message_id: str
    conversation_id: str
    role: Role
    origin: MessageOrigin
    content: str
    source_event_id: str | None
    created_at: AwareDatetime
    trusted: bool = True


@dataclass(frozen=True, slots=True)
class EventEnvelope:
    event_id: str
    conversation_id: str
    name: str
    source: str
    occurred_at: AwareDatetime
    idempotency_key: str
    payload_json: str


def redact_secrets(text: str, secrets: Sequence[SecretStr]) -> str:
    redacted = text
    values = sorted(
        {value for secret in secrets if (value := secret.get_secret_value())},
        key=len,
        reverse=True,
    )
    for value in values:
        redacted = redacted.replace(value, "***")
    return re.sub(r"(?i)([a-z][a-z0-9+.-]*://)[^\s/]+@", r"\1***@", redacted)


class EventDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: EventAction = Field(
        description=(
            "speak to message the user now, note to remember for the next chat turn, "
            "or ignore if noise."
        )
    )
    message: str = Field(
        default="",
        max_length=400,
        description=(
            "Natural 1-2 sentence Japanese message to send now when action is speak; "
            "empty otherwise."
        ),
    )
    note: str = Field(
        default="",
        max_length=240,
        description=(
            "Concise factual note for the next chat turn when action is speak or note."
        ),
    )
    reason: str = Field(
        min_length=1,
        max_length=160,
        description="Short reason why this action was chosen.",
    )


class CoreDemotion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    block: MemoryBlock = Field(description="Core memory block to demote the fact from.")
    old_text: str = Field(
        min_length=1,
        description="Exact snippet that must occur exactly once in the block.",
    )
    reason: str = Field(
        min_length=1,
        description="Why the fact is no longer current enough for core memory.",
    )


class CoreMemoryOp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: MemoryOpAction = Field(description="Core memory edit operation.")
    block: MemoryBlock = Field(description="Core memory block to edit.")
    content: str = Field(
        default="",
        description="New text for append, replace, or rewrite operations.",
    )
    old_text: str = Field(
        default="",
        description="Exact snippet to replace or delete.",
    )
    reason: str = Field(
        min_length=1,
        description="Why the core memory changes.",
    )


class UserMemoryOp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: MemoryOpAction = Field(description="User memory edit operation.")
    content: str = Field(
        default="",
        description="New text for append, replace, or rewrite operations.",
    )
    old_text: str = Field(
        default="",
        description="Exact snippet to replace or delete.",
    )
    reason: str = Field(
        min_length=1,
        description="Why the user memory changes.",
    )


class DailyExtractionItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(
        min_length=1,
        description="One-line summary of the durable fact.",
    )
    quote: str = Field(
        default="",
        description="Short supporting quote from the source turn.",
    )
    tags: tuple[str, ...] = Field(
        default=(),
        description="Short topical tags for recall.",
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Durability or significance from 0.0 to 1.0.",
    )


class NoteUpdateOp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str = Field(
        min_length=1,
        description="Lowercase note slug that maps to notes/<slug>.md.",
    )
    heading: str = Field(
        min_length=1,
        description="Heading of the note section to update.",
    )
    action: MemoryOpAction = Field(description="Note edit operation.")
    content: str = Field(
        default="",
        description="New text for append, replace, or rewrite operations.",
    )
    old_text: str = Field(
        default="",
        description="Exact snippet to replace or delete.",
    )
    reason: str = Field(
        min_length=1,
        description="Why the note changes.",
    )


class MemoryExtractionPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    demotions: tuple[CoreDemotion, ...] = Field(
        default=(),
        description="Core facts that should be demoted to daily memory.",
    )
    core_ops: tuple[CoreMemoryOp, ...] = Field(
        default=(),
        description="Edits to MEMORY.md core blocks.",
    )
    user_ops: tuple[UserMemoryOp, ...] = Field(
        default=(),
        description="Edits to USER.md.",
    )
    daily_entries: tuple[DailyExtractionItem, ...] = Field(
        default=(),
        description="Daily memory entries extracted from the turn.",
    )
    note_ops: tuple[NoteUpdateOp, ...] = Field(
        default=(),
        description="Long-lived note updates.",
    )


class CompactionOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(
        min_length=1,
        description="Rolling summary that replaces the compacted messages.",
    )
    daily_digest: str = Field(
        default="",
        description="Optional digest to append to the daily memory file.",
    )


@dataclass(frozen=True, slots=True)
class EventRecord:
    event_id: str
    conversation_id: str
    idempotency_key: str
    name: str
    source: str
    occurred_at: AwareDatetime
    received_at: AwareDatetime
    status: EventStatus
    action: EventAction
    reason: str
    note: str
    payload_json: str
    failure_reason: str
    surfaced_at: AwareDatetime | None


@dataclass(frozen=True, slots=True)
class PolicyOutcome:
    action: EventAction
    reason: str


@dataclass(frozen=True, slots=True)
class ProactiveNotice:
    conversation_id: str
    speaker_name: str
    content: str
    event_id: str
    created_at: AwareDatetime


@dataclass(frozen=True, slots=True)
class ProactivePolicy:
    daily_cap: int
    quiet_hours_start: int
    quiet_hours_end: int
    user_active_minutes: int
    tz: tzinfo = UTC


@dataclass(frozen=True, slots=True)
class TimelineItem:
    kind: TimelineKind
    conversation_id: str
    content: str
    created_at: AwareDatetime
    item_id: str
    event_id: str | None = None
    origin: MessageOrigin | None = None


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    conversation_id: str
    reply: str
    message_id: str
    surfaced_event_ids: tuple[str, ...]
    recalled_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EventReceipt:
    event_id: str
    duplicate: bool
    status: EventStatus


@dataclass(frozen=True, slots=True)
class ConversationCounts:
    messages: int = 0
    events: int = 0
