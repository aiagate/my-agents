"""APScheduler-backed scheduled jobs and two-stage heartbeat monitoring."""

import asyncio
import difflib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from apscheduler.jobstores.base import JobLookupError
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers import (
    SchedulerAlreadyRunningError,
    SchedulerNotRunningError,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy.exc import SQLAlchemyError

from my_agents.bus import EventBus, HeartbeatEvent, ScheduledTaskEvent
from my_agents.llm import LLMClient
from my_agents.result import AppError, Err, Ok, Result

_LOG = logging.getLogger(__name__)

# APScheduler pickles job callables and args, so the bus and callbacks live in
# module-level registries keyed by service_key instead of being job arguments.
_BUSES: dict[str, EventBus] = {}
_CALLBACKS: dict[str, dict[str, Callable[[], Awaitable[Any]]]] = {}


async def _run_scheduled_dispatch(
    service_key: str, job_id: str, prompt: str, payload: dict[str, Any]
) -> None:
    bus = _BUSES.get(service_key)
    if bus is None:
        _LOG.warning("no EventBus registered for scheduler %s", service_key)
        return
    published = await bus.publish(
        ScheduledTaskEvent(job_id=job_id, prompt=prompt, payload=payload)
    )
    if isinstance(published, Err):
        _LOG.warning("failed to publish scheduled task %s: %s", job_id, published.error)


async def _run_interval_callback(service_key: str, callback_key: str) -> None:
    callbacks = _CALLBACKS.get(service_key)
    callback = callbacks.get(callback_key) if callbacks is not None else None
    if callback is None:
        _LOG.warning(
            "no callback %r registered for scheduler %s", callback_key, service_key
        )
        return
    await callback()


def _not_running() -> AppError:
    return AppError("scheduler_not_running", "scheduler is not running")


@dataclass(frozen=True, slots=True)
class ScheduledJobInfo:
    job_id: str
    next_run_time: str | None


class SchedulerService:
    def __init__(
        self, db_path: Path, bus: EventBus, *, service_key: str = "default"
    ) -> None:
        self._db_path = db_path
        self._bus = bus
        self._service_key = service_key
        self._callbacks: dict[str, Callable[[], Awaitable[Any]]] = {}
        self._scheduler: AsyncIOScheduler | None = None

    def start(self) -> Result[None, AppError]:
        if self._scheduler is not None:
            return Err(
                AppError("scheduler_already_started", "scheduler is already running")
            )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return Err(
                AppError(
                    "scheduler_no_event_loop",
                    "scheduler must start inside a running event loop",
                )
            )
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        scheduler = AsyncIOScheduler(
            jobstores={
                "default": SQLAlchemyJobStore(
                    url=f"sqlite:///{self._db_path.resolve()}"
                )
            }
        )
        _BUSES[self._service_key] = self._bus
        _CALLBACKS[self._service_key] = self._callbacks
        try:
            scheduler.start()
        except (SchedulerAlreadyRunningError, SQLAlchemyError, OSError) as exc:
            _BUSES.pop(self._service_key, None)
            _CALLBACKS.pop(self._service_key, None)
            return Err(
                AppError(
                    "scheduler_start_failed", "failed to start scheduler", str(exc)
                )
            )
        self._scheduler = scheduler
        return Ok(None)

    def stop(self) -> None:
        scheduler, self._scheduler = self._scheduler, None
        if scheduler is not None:
            try:
                scheduler.shutdown(wait=False)
            except SchedulerNotRunningError:
                pass
        _BUSES.pop(self._service_key, None)
        _CALLBACKS.pop(self._service_key, None)

    def schedule_once(
        self,
        job_id: str,
        run_at: datetime,
        prompt: str,
        payload: dict[str, Any] | None = None,
        *,
        replace_existing: bool = True,
    ) -> Result[str, AppError]:
        return self._add_job(
            _run_scheduled_dispatch,
            "date",
            job_id,
            (self._service_key, job_id, prompt, payload or {}),
            replace_existing=replace_existing,
            run_date=run_at,
        )

    def schedule_cron(
        self,
        job_id: str,
        *,
        hour: int,
        minute: int = 0,
        prompt: str,
        payload: dict[str, Any] | None = None,
        replace_existing: bool = True,
    ) -> Result[str, AppError]:
        return self._add_job(
            _run_scheduled_dispatch,
            "cron",
            job_id,
            (self._service_key, job_id, prompt, payload or {}),
            replace_existing=replace_existing,
            hour=hour,
            minute=minute,
        )

    def schedule_cron_callback(
        self, job_id: str, *, hour: int, minute: int = 0, callback_key: str
    ) -> Result[str, AppError]:
        if not job_id.strip() or not callback_key.strip():
            return Err(
                AppError("invalid_schedule", "job_id and callback_key are required")
            )
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            return Err(
                AppError("invalid_schedule", "hour must be 0-23 and minute 0-59")
            )
        return self._add_job(
            _run_interval_callback,
            CronTrigger(hour=hour, minute=minute),
            job_id,
            (self._service_key, callback_key),
        )

    def register_callback(
        self, callback_key: str, fn: Callable[[], Awaitable[Any]]
    ) -> None:
        self._callbacks[callback_key] = fn

    def schedule_interval(
        self, job_id: str, *, seconds: int, callback_key: str
    ) -> Result[str, AppError]:
        if seconds <= 0:
            return Err(
                AppError("invalid_schedule", "interval seconds must be positive")
            )
        if callback_key not in self._callbacks:
            return Err(
                AppError(
                    "callback_not_registered",
                    f"unknown callback: {callback_key}",
                )
            )
        return self._add_job(
            _run_interval_callback,
            "interval",
            job_id,
            (self._service_key, callback_key),
            seconds=seconds,
        )

    def remove_job(self, job_id: str) -> Result[None, AppError]:
        scheduler = self._scheduler
        if scheduler is None:
            return Err(_not_running())
        try:
            scheduler.remove_job(job_id)
        except JobLookupError:
            return Err(AppError("job_not_found", f"job not found: {job_id}"))
        except (SQLAlchemyError, SchedulerNotRunningError) as exc:
            return Err(AppError("scheduler_error", "failed to remove job", str(exc)))
        return Ok(None)

    def list_jobs(self) -> Result[list[ScheduledJobInfo], AppError]:
        scheduler = self._scheduler
        if scheduler is None:
            return Err(_not_running())
        try:
            jobs = scheduler.get_jobs()
        except (SQLAlchemyError, SchedulerNotRunningError) as exc:
            return Err(AppError("scheduler_error", "failed to list jobs", str(exc)))
        infos: list[ScheduledJobInfo] = []
        for job in jobs:
            if job.id is None:
                continue
            next_run = getattr(job, "next_run_time", None)
            infos.append(
                ScheduledJobInfo(
                    job_id=job.id,
                    next_run_time=next_run.isoformat() if next_run else None,
                )
            )
        return Ok(infos)

    def _add_job(
        self,
        func: Callable[..., Awaitable[None]],
        trigger: str | BaseTrigger,
        job_id: str,
        args: tuple[Any, ...],
        *,
        replace_existing: bool = True,
        **trigger_args: Any,
    ) -> Result[str, AppError]:
        scheduler = self._scheduler
        if scheduler is None:
            return Err(_not_running())
        if not replace_existing and scheduler.get_job(job_id) is not None:
            return Err(AppError("job_already_exists", f"job already exists: {job_id}"))
        try:
            scheduler.add_job(
                func,
                trigger,
                args=args,
                id=job_id,
                replace_existing=replace_existing,
                **trigger_args,
            )
        except (SQLAlchemyError, ValueError, TypeError) as exc:
            return Err(AppError("invalid_schedule", "failed to schedule job", str(exc)))
        return Ok(job_id)


HEARTBEAT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "heartbeat_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "should_notify": {"type": "boolean"},
                "summary": {"type": "string"},
            },
            "required": ["should_notify", "summary"],
            "additionalProperties": False,
        },
    },
}

_HEARTBEAT_SYSTEM_PROMPT = (
    "You classify changes detected by a heartbeat monitor for a personal agent.\n"
    "1. Read the unified diff of the monitored snapshot.\n"
    "2. Decide whether the change matters to the user. Set should_notify=true only"
    " for meaningful changes; false for noise such as timestamps, formatting or"
    " expected churn.\n"
    "3. Write one short sentence in the user's language describing the change.\n"
    "Reply with only the JSON object required by the response schema."
)


@dataclass(frozen=True, slots=True)
class HeartbeatCheckResult:
    changed: bool
    escalated: bool
    summary: str
    diff: str


_SILENT = HeartbeatCheckResult(changed=False, escalated=False, summary="", diff="")


def _diff_text(previous: str, current: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            previous.splitlines(),
            current.splitlines(),
            fromfile="previous",
            tofile="current",
            lineterm="",
        )
    )


def _parse_classification(content: str) -> Result[tuple[bool, str], AppError]:
    try:
        data = json.loads(content)
    except (TypeError, ValueError) as exc:
        return Err(
            AppError(
                "heartbeat_classifier_failed",
                "classifier returned invalid JSON",
                str(exc),
            )
        )
    if not isinstance(data, dict):
        return Err(
            AppError(
                "heartbeat_classifier_failed",
                "classifier output is not an object",
            )
        )
    should_notify = data.get("should_notify")
    summary = data.get("summary")
    if type(should_notify) is not bool or not isinstance(summary, str):
        return Err(
            AppError(
                "heartbeat_classifier_failed",
                "classifier output is missing required keys",
            )
        )
    return Ok((should_notify, summary))


class HeartbeatMonitor:
    def __init__(
        self,
        bus: EventBus,
        probe: Callable[[], Awaitable[Result[str, AppError]]],
        *,
        llm_client: LLMClient | None = None,
        light_model: str | None = None,
        baseline_silent: bool = True,
    ) -> None:
        self._bus = bus
        self._probe = probe
        self._llm = llm_client
        self._light_model = light_model
        self._baseline_silent = baseline_silent
        self._previous: str | None = None

    async def check(self) -> Result[HeartbeatCheckResult, AppError]:
        probed = await self._probe()
        if isinstance(probed, Err):
            return probed
        snapshot = probed.value
        previous = self._previous
        if previous is None and self._baseline_silent:
            self._previous = snapshot
            return Ok(_SILENT)
        if previous == snapshot:
            return Ok(_SILENT)
        diff = _diff_text(previous or "", snapshot)
        if self._llm is None:
            return await self._notify("environment changed", diff, snapshot)

        classified = await self._classify(self._llm, diff)
        if isinstance(classified, Err):
            return classified
        should_notify, summary = classified.value
        if not should_notify:
            self._previous = snapshot
            return Ok(
                HeartbeatCheckResult(
                    changed=True, escalated=False, summary=summary, diff=diff
                )
            )
        return await self._notify(summary, diff, snapshot)

    async def _classify(
        self, llm: LLMClient, diff: str
    ) -> Result[tuple[bool, str], AppError]:
        response = await llm.chat(
            messages=[
                {"role": "system", "content": _HEARTBEAT_SYSTEM_PROMPT},
                {"role": "user", "content": f"```diff\n{diff}\n```"},
            ],
            response_format=HEARTBEAT_RESPONSE_FORMAT,
            model=self._light_model,
        )
        if isinstance(response, Err):
            return Err(
                AppError(
                    "heartbeat_classifier_failed",
                    "classifier call failed",
                    str(response.error),
                )
            )
        return _parse_classification(response.value.content)

    async def _notify(
        self, summary: str, diff: str, snapshot: str
    ) -> Result[HeartbeatCheckResult, AppError]:
        published = await self._bus.publish(HeartbeatEvent(summary=summary, diff=diff))
        if isinstance(published, Err):
            return Err(published.error)
        # Advance only after a confirmed publish so a failed run is retried.
        self._previous = snapshot
        return Ok(
            HeartbeatCheckResult(
                changed=True, escalated=True, summary=summary, diff=diff
            )
        )
