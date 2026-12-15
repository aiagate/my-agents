from dataclasses import dataclass
from typing import Any, Literal, Protocol

from my_agents.events.models import WorkerCompletedEvent
from my_agents.recovery import Checkpoint

type JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class JobRecord:
    job_id: str
    kind: str
    status: JobStatus
    payload: dict[str, Any]
    result_summary: str
    inbox_path: str
    created_at: str
    updated_at: str


class JobStore(Protocol):
    def checkpoint(self, job_id: str) -> Checkpoint: ...
    def unpublished(self) -> list[WorkerCompletedEvent]: ...
    async def start(self) -> None: ...
    async def create_job(self, job_id: str, kind: str, payload: dict[str, Any]) -> JobRecord: ...
    async def update_job(
        self, job_id: str, *, status: JobStatus, result_summary: str = "", inbox_path: str = ""
    ) -> JobRecord: ...
    async def get_job(self, job_id: str) -> JobRecord: ...
    async def list_jobs(self, status: str | None = None) -> list[JobRecord]: ...
