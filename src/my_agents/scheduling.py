import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from difflib import unified_diff
from pathlib import Path
from typing import Annotated
from uuid import uuid4
from weakref import WeakValueDictionary

from apscheduler.job import Job
from apscheduler.jobstores.base import ConflictingIdError
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter
from pydantic_ai import Agent, FunctionToolset

from my_agents.events.models import HeartbeatEvent, ScheduledTaskEvent
from my_agents.validation import NonEmpty

_LOG = logging.getLogger(__name__)

# User schedules live in the persistent (or memory) default store. Harness jobs
# live in a per-process memory store so re-registering them on startup can never
# replace or delete a user job that happens to share the id.
DEFAULT_JOBSTORE = "default"
BUILTIN_JOBSTORE = "builtin"

# Persist only the database identity, not the live bus or callback objects.
_services = WeakValueDictionary()


def is_builtin_job(job: Job) -> bool:
    return getattr(job, "_jobstore_alias", DEFAULT_JOBSTORE) == BUILTIN_JOBSTORE


async def _fire(key, job_id, prompt, payload, use_callback, jobstore=DEFAULT_JOBSTORE):
    # A job can outlive the service that scheduled it (process restart or a
    # second worker), so a missing registry entry only skips this run.
    service = _services.get(key)
    if service is None:
        _LOG.warning("scheduler %s is not running; skipping job %s", key, job_id)
        return
    if use_callback:
        # Callbacks are scoped by store so a legacy persisted harness row in the
        # default store cannot fire the built-in callback a second time.
        callback = service._callbacks.get((jobstore, job_id))
        if callback is None:
            _LOG.warning("no callback registered for %s job %s; skipping run", jobstore, job_id)
            return
        result = callback()
        if inspect.isawaitable(result):
            await result
    else:
        await service.publish(ScheduledTaskEvent(job_id=job_id, prompt=prompt, payload=payload))


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: NonEmpty
    prompt: NonEmpty


class DailySchedule(Schedule):
    hour: Annotated[int, Field(strict=True, ge=0, le=23)]
    minute: Annotated[int, Field(strict=True, ge=0, le=59)] = 0


class OnceSchedule(Schedule):
    run_at: AwareDatetime


schedule_input = TypeAdapter(DailySchedule | OnceSchedule)


class AgentScheduler:
    def __init__(self, publish: Callable[[ScheduledTaskEvent], Awaitable[None]], db_path: Path | None = None):
        self.publish = publish
        self._key = str(db_path.resolve()) if db_path else uuid4().hex
        self._callbacks = {}
        stores = {BUILTIN_JOBSTORE: MemoryJobStore()}
        if db_path:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            stores[DEFAULT_JOBSTORE] = SQLAlchemyJobStore(url=f"sqlite:///{db_path.resolve()}")
        else:
            stores[DEFAULT_JOBSTORE] = MemoryJobStore()
        self._scheduler = AsyncIOScheduler(jobstores=stores)

    def start(self) -> None:
        if self._scheduler.running:
            return
        if self._key in _services:
            raise RuntimeError("scheduler database already in use")
        self._scheduler.start()
        _services[self._key] = self
        self._drop_legacy_builtin_jobs()

    def _drop_legacy_builtin_jobs(self) -> None:
        # Older versions persisted harness jobs in the default store. They can no
        # longer fire (callbacks are store-scoped) and would shadow a user job
        # listed under the same id, so drop them. User jobs never use callbacks.
        for job in self._scheduler.get_jobs(DEFAULT_JOBSTORE):
            if (
                job.id in {"heartbeat", "daily_consolidation"}
                and job.func is _fire
                and job.args == (self._key, job.id, "", {}, True)
            ):
                job.remove()

    def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            _services.pop(self._key, None)

    def _add(self, job_id, trigger, prompt, payload, callback, replace_existing, *, builtin=False, **options):
        jobstore = BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE
        key = (jobstore, job_id)
        job = self._scheduler.add_job(
            _fire,
            trigger,
            id=job_id,
            jobstore=jobstore,
            replace_existing=replace_existing,
            args=(self._key, job_id, prompt, payload or {}, callback is not None, jobstore),
            **options,
        )
        if callback is not None:
            self._callbacks[key] = callback
        else:
            self._callbacks.pop(key, None)
        return job.id

    def add_cron_job(
        self,
        job_id: str,
        *,
        hour: int,
        minute: int = 0,
        prompt="",
        payload=None,
        callback=None,
        replace_existing: bool = True,
        builtin: bool = False,
    ) -> str:
        if not job_id.strip():
            raise ValueError("job_id must not be empty")
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            raise ValueError("hour must be 0-23 and minute must be 0-59")
        return self._add(
            job_id, "cron", prompt, payload, callback, replace_existing, builtin=builtin, hour=hour, minute=minute
        )

    def add_interval_job(
        self,
        job_id: str,
        *,
        seconds: int,
        prompt="",
        payload=None,
        callback=None,
        replace_existing: bool = True,
        builtin: bool = False,
    ) -> str:
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        return self._add(
            job_id, "interval", prompt, payload, callback, replace_existing, builtin=builtin, seconds=seconds
        )

    def add_once_job(
        self,
        job_id: str,
        run_at: datetime,
        prompt: str,
        payload=None,
        *,
        replace_existing: bool = True,
        builtin: bool = False,
    ) -> str:
        return self._add(job_id, "date", prompt, payload, None, replace_existing, builtin=builtin, run_date=run_at)

    def now(self) -> datetime:
        return datetime.now(self._scheduler.timezone)

    def save_schedule(self, task: DailySchedule | OnceSchedule, *, replace_existing: bool) -> str:
        job_id = task.job_id.strip()
        if isinstance(task, OnceSchedule):
            if task.run_at <= self.now():
                raise ValueError("run_at must be in the future")
            return self.add_once_job(job_id, task.run_at, task.prompt, replace_existing=replace_existing)
        return self.add_cron_job(
            job_id, hour=task.hour, minute=task.minute, prompt=task.prompt, replace_existing=replace_existing
        )

    def toolset(self) -> FunctionToolset:
        tools = FunctionToolset(
            instructions=(
                "Use schedule_task for daily tasks and reminders. Resolve relative dates in scheduler "
                "time unless specified. Clarify ambiguous times. Only report success on created=true. Include "
                "the name and next_run_time with timezone. Explain failures and offer PWA settings for name conflicts."
            )
        )

        @tools.tool_plain
        async def schedule_task(task: DailySchedule | OnceSchedule) -> dict:
            """Create a task with a self-contained prompt. Use daily server time or a future ISO time with offset."""
            try:
                job_id = self.save_schedule(task, replace_existing=False)
            except ConflictingIdError:
                return {"created": False, "error": "Task name already exists. Ask before renaming."}
            except ValueError as exc:
                return {"created": False, "error": str(exc)}
            job = self._scheduler.get_job(job_id, jobstore=DEFAULT_JOBSTORE)
            return {"created": True, "job_id": job_id, "next_run_time": job.next_run_time.isoformat()}

        return tools

    def remove_job(self, job_id: str, *, builtin: bool = False) -> None:
        jobstore = BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE
        self._scheduler.remove_job(job_id, jobstore=jobstore)
        self._callbacks.pop((jobstore, job_id), None)

    def list_jobs(self, *, builtin: bool | None = None) -> list[Job]:
        if builtin is None:
            return self._scheduler.get_jobs()
        return self._scheduler.get_jobs(BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE)


class HeartbeatMonitor:
    def __init__(self, publish: Callable[[HeartbeatEvent], Awaitable[None]], check_fn, *, model=None):
        self.publish, self.check_fn, self.model = publish, check_fn, model
        self._previous = None

    def record_write(self, name: str, before: tuple[int, int, int] | None, after: tuple[int, int, int]) -> None:
        """Advance only the committed note, preserving unrelated changes between checks."""
        if isinstance(self._previous, dict) and self._previous.get(name) == before:
            self._previous[name] = after

    async def check_once(self) -> HeartbeatEvent | None:
        current = self.check_fn()
        if inspect.isawaitable(current):
            current = await current
        previous = self._previous
        if previous is None or current == previous:
            self._previous = current
            return None
        if isinstance(current, dict):
            event = HeartbeatEvent(
                added=sorted(current.keys() - previous.keys()),
                modified=sorted(key for key in current.keys() & previous.keys() if current[key] != previous[key]),
                removed=sorted(previous.keys() - current.keys()),
            )
        else:
            event = await self._text_event(previous, current)
        await self.publish(event)
        self._previous = current
        return event

    async def _text_event(self, previous: str, current: str) -> HeartbeatEvent:
        diff = "\n".join(unified_diff(previous.splitlines(), current.splitlines(), lineterm=""))
        summary = current
        if self.model is not None:
            summary = (await Agent(self.model, instructions="Summarize the change.").run(diff)).output
        return HeartbeatEvent(summary=summary, diff=diff)
