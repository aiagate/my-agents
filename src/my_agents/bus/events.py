"""Unified event types and their JSON (de)serialization."""

import json
from dataclasses import MISSING, asdict, dataclass, field, fields
from datetime import UTC, datetime
from typing import Any, Literal, get_args, get_origin, get_type_hints
from uuid import uuid4

from my_agents.result import AppError, Err, Ok, Result


def _new_event_id() -> str:
    return uuid4().hex


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class UserMessageEvent:
    text: str
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["user_message"] = "user_message"


@dataclass(frozen=True, slots=True)
class WorkerCompletedEvent:
    task_id: str
    kind: str
    status: str
    summary: str
    inbox_path: str = ""
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["worker_completed"] = "worker_completed"


@dataclass(frozen=True, slots=True)
class McpNotificationEvent:
    source: str
    event_name: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["mcp_notification"] = "mcp_notification"


@dataclass(frozen=True, slots=True)
class ScheduledTaskEvent:
    job_id: str
    prompt: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["scheduled_task"] = "scheduled_task"


@dataclass(frozen=True, slots=True)
class HeartbeatEvent:
    summary: str
    diff: str = ""
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["heartbeat"] = "heartbeat"


@dataclass(frozen=True, slots=True)
class ApprovalRequestEvent:
    request_id: str
    task_id: str
    action_summary: str
    reason: str = ""
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["approval_request"] = "approval_request"


@dataclass(frozen=True, slots=True)
class ApprovalResponseEvent:
    request_id: str
    approved: bool
    event_id: str = field(default_factory=_new_event_id)
    created_at: str = field(default_factory=_utc_now)
    event_type: Literal["approval_response"] = "approval_response"


type Event = (
    UserMessageEvent
    | WorkerCompletedEvent
    | McpNotificationEvent
    | ScheduledTaskEvent
    | HeartbeatEvent
    | ApprovalRequestEvent
    | ApprovalResponseEvent
)

_EVENT_CLASSES: dict[str, type[Any]] = {
    "user_message": UserMessageEvent,
    "worker_completed": WorkerCompletedEvent,
    "mcp_notification": McpNotificationEvent,
    "scheduled_task": ScheduledTaskEvent,
    "heartbeat": HeartbeatEvent,
    "approval_request": ApprovalRequestEvent,
    "approval_response": ApprovalResponseEvent,
}


def _matches_type(value: object, hint: Any) -> bool:
    if hint is Any:
        return True
    origin = get_origin(hint)
    if origin is Literal:
        return type(value) is str and value in get_args(hint)
    if origin is dict:
        key_type, value_type = get_args(hint)
        return isinstance(value, dict) and all(
            _matches_type(key, key_type) and _matches_type(item, value_type)
            for key, item in value.items()
        )
    if hint is bool:
        return type(value) is bool
    if hint is str:
        return type(value) is str
    return False


def _validate_payload(event_cls: type[Any], payload: dict[str, Any]) -> str | None:
    hints = get_type_hints(event_cls)
    extra = sorted(payload.keys() - hints.keys())
    if extra:
        return f"unexpected fields: {', '.join(extra)}"
    for name, value in payload.items():
        if not _matches_type(value, hints[name]):
            return f"invalid type for field: {name}"
    missing = [
        item.name
        for item in fields(event_cls)
        if item.default is MISSING
        and item.default_factory is MISSING
        and item.name not in payload
    ]
    if missing:
        return f"missing fields: {', '.join(missing)}"
    return None


def serialize_event(event: Event) -> Result[str, AppError]:
    try:
        return Ok(json.dumps(asdict(event), ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        return Err(AppError("invalid_event", "event is not serializable", str(exc)))


def deserialize_event(raw: str) -> Result[Event, AppError]:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return Err(AppError("invalid_event", "malformed JSON", str(exc)))
    if not isinstance(payload, dict):
        return Err(AppError("invalid_event", "event payload must be an object"))
    event_type = payload.get("event_type")
    if not isinstance(event_type, str):
        return Err(AppError("invalid_event", "missing or invalid event_type"))
    event_cls = _EVENT_CLASSES.get(event_type)
    if event_cls is None:
        return Err(AppError("invalid_event", f"unknown event_type: {event_type}"))
    problem = _validate_payload(event_cls, payload)
    if problem is not None:
        return Err(AppError("invalid_event", problem))
    return Ok(event_cls(**payload))
