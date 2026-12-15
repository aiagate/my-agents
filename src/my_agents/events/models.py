"""Persisted event payloads, discriminated by their wire type."""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Event(BaseModel):
    model_config = ConfigDict(extra="allow")
    event_id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class UserMessageEvent(_Event):
    text: str | list[dict[str, Any]]
    event_type: Literal["user_message"] = "user_message"


class WorkerCompletedEvent(_Event):
    task_id: str
    kind: str
    status: str
    summary: str
    inbox_path: str = ""
    denied: bool = False
    event_type: Literal["worker_completed"] = "worker_completed"


class McpNotificationEvent(_Event):
    source: str
    event_name: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    event_type: Literal["mcp_notification", "mcp_event"] = "mcp_notification"


class ScheduledTaskEvent(_Event):
    job_id: str
    prompt: str
    payload: dict[str, Any] = Field(default_factory=dict)
    event_type: Literal["scheduled_task", "scheduled_trigger"] = "scheduled_task"


class HeartbeatEvent(_Event):
    added: list[str] = Field(default_factory=list)
    modified: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    summary: str = ""
    diff: str = ""
    event_type: Literal["heartbeat", "heartbeat_alert"] = "heartbeat"


class ApprovalRequestEvent(_Event):
    request_id: str
    task_id: str
    action_summary: str
    reason: str = ""
    event_type: Literal["approval_request", "cua_approval_request"] = "approval_request"


class ApprovalResponseEvent(_Event):
    request_id: str
    approved: bool = Field(strict=True)
    event_type: Literal["approval_response", "cua_approval_response"] = "approval_response"


type Event = (
    UserMessageEvent
    | WorkerCompletedEvent
    | McpNotificationEvent
    | ScheduledTaskEvent
    | HeartbeatEvent
    | ApprovalRequestEvent
    | ApprovalResponseEvent
)

_adapter = TypeAdapter(Annotated[Event, Field(discriminator="event_type")])


def serialize_event(event: Event) -> str:
    return event.model_dump_json()


def deserialize_event(raw: str) -> Event:
    return _adapter.validate_json(raw)
