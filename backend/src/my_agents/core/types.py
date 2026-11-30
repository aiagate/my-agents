__all__ = [
    "AppError",
    "AppErrorKind",
    "CharacterDecision",
    "ChatReceipt",
    "DEFAULT_CONVERSATION_ID",
    "DEFAULT_TIMELINE_LIMIT",
    "EventReceipt",
    "EventStatus",
    "MessageOrigin",
    "ProactiveNotice",
    "Record",
    "RecordKind",
    "SecretStr",
    "StandingMemory",
    "TimelineItem",
    "TimelineKind",
    "redact_secrets",
]

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr

DEFAULT_CONVERSATION_ID = "default"
DEFAULT_TIMELINE_LIMIT = 50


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


class MessageOrigin(StrEnum):
    USER = "user"
    REPLY = "reply"
    PROACTIVE = "proactive"


class EventStatus(StrEnum):
    RECEIVED = "received"


class TimelineKind(StrEnum):
    TURN = "turn"
    REACTION = "reaction"
    ERROR = "error"
    STATUS = "status"


@dataclass(frozen=True, slots=True)
class StandingMemory:
    soul_md: str
    user_md: str = ""
    memory_md: str = ""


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


@dataclass(frozen=True, slots=True)
class ProactiveNotice:
    conversation_id: str
    speaker_name: str
    content: str
    event_id: str
    created_at: AwareDatetime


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
class EventReceipt:
    event_id: str
    duplicate: bool
    status: EventStatus


@dataclass(frozen=True, slots=True)
class ChatReceipt:
    message_id: str


class RecordKind(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    OBSERVATION = "observation"
    HEARTBEAT = "heartbeat"
    REFLECTION = "reflection"
    TOOL_RESULT = "tool_result"
    REACTION = "reaction"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Record:
    record_id: str
    kind: RecordKind
    occurred_at: AwareDatetime
    received_at: AwareDatetime
    source: str
    name: str
    content: str
    data_json: str = "{}"
    related_id: str | None = None
    external_id: str | None = None


class CharacterDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    speech: str | None = Field(
        default=None, description="What to say aloud, if anything."
    )
    reaction: str | None = Field(
        default=None, description="An emoji or brief reaction when suitable."
    )
