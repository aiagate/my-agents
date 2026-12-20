import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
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
from pydantic_ai import FunctionToolset

from my_agents.events.models import ScheduledTaskEvent
from my_agents.execution import BashExecutor
from my_agents.validation import NonEmpty, Timeout

_LOG = logging.getLogger(__name__)

SCHEDULE_TASK_INSTRUCTIONS = (
    "Use schedule_task for daily, interval (interval_minutes), or one-off (run_at) tasks and reminders. "
    "Resolve relative dates in scheduler time unless specified. Clarify ambiguous times. "
    "Optional check={command, timeout_sec} runs in the bash sandbox before triggering: exit 0 with "
    "empty stdout skips the run, exit 0 with non-empty stdout triggers the task with stdout attached, "
    "and non-zero exit or timeout reports a failure. Only report success on created=true. Include the "
    "name and next_run_time with timezone. If web_push_devices is 0, mention PWA notification settings "
    "(bell icon). Explain failures and offer PWA settings for name conflicts."
)

# User schedules live in the persistent (or memory) default store. Harness jobs
# live in a per-process memory store so re-registering them on startup can never
# replace or delete a user job that happens to share the id.
DEFAULT_JOBSTORE = "default"
BUILTIN_JOBSTORE = "builtin"

# Persist only the database identity, not the live bus or callback objects.
_services = WeakValueDictionary()


def is_builtin_job(job: Job) -> bool:
    return getattr(job, "_jobstore_alias", DEFAULT_JOBSTORE) == BUILTIN_JOBSTORE


async def _fire(key, job_id, prompt, payload, use_callback, jobstore):
    # A job can outlive the service that scheduled it (process restart or a
    # second worker), so a missing registry entry only skips this run.
    service = _services.get(key)
    if service is None:
        _LOG.warning("scheduler %s is not running; skipping job %s", key, job_id)
        return
    if use_callback:
        # Callbacks are scoped by store so a default-store job cannot fire the
        # built-in callback a second time.
        callback = service._callbacks.get((jobstore, job_id))
        if callback is None:
            _LOG.warning("no callback registered for %s job %s; skipping run", jobstore, job_id)
            return
        result = callback()
        if inspect.isawaitable(result):
            await result
        return

    event_payload = dict(payload) if isinstance(payload, dict) else {}
    check = event_payload.get("check")
    if isinstance(check, dict):
        event_payload.pop("check", None)
        command = check.get("command")
        timeout_sec = check.get("timeout_sec")
        if service.bash is None:
            event_payload.update(check_failed=True, check_error="bash sandbox is not configured")
        elif not isinstance(command, str) or isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
            event_payload.update(check_failed=True, check_error="invalid schedule check configuration")
        else:
            try:
                result = await service.bash.execute(command, timeout_sec)
            except Exception as exc:
                _LOG.warning("scheduled check %s crashed (%s)", job_id, type(exc).__name__)
                event_payload.update(check_failed=True, check_error=f"{type(exc).__name__}: {exc}")
            else:
                if result.timed_out or result.exit_code != 0:
                    event_payload.update(
                        check_failed=True,
                        exit_code=result.exit_code,
                        timed_out=result.timed_out,
                        check_stderr=result.stderr.strip(),
                        check_stdout=result.stdout.strip(),
                    )
                else:
                    output = result.stdout.strip()
                    if not output:
                        _LOG.info("scheduled check %s produced no output; skipping run", job_id)
                        return
                    event_payload["check_output"] = output
    await service.publish(ScheduledTaskEvent(job_id=job_id, prompt=prompt, payload=event_payload))


class ScheduleCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: NonEmpty
    timeout_sec: Timeout


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: NonEmpty
    prompt: NonEmpty
    check: ScheduleCheck | None = None


class DailySchedule(Schedule):
    hour: Annotated[int, Field(strict=True, ge=0, le=23)]
    minute: Annotated[int, Field(strict=True, ge=0, le=59)] = 0


class IntervalSchedule(Schedule):
    interval_minutes: Annotated[int, Field(strict=True, ge=1)]


class OnceSchedule(Schedule):
    run_at: AwareDatetime


schedule_input = TypeAdapter(DailySchedule | IntervalSchedule | OnceSchedule)


class AgentScheduler:
    def __init__(
        self,
        publish: Callable[[ScheduledTaskEvent], Awaitable[None]],
        db_path: Path | None = None,
        *,
        bash: BashExecutor | None = None,
        push_devices: Callable[[], int] | None = None,
    ):
        self.publish = publish
        self.bash = bash
        self._push_devices = push_devices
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

    def save_schedule(self, task: DailySchedule | IntervalSchedule | OnceSchedule, *, replace_existing: bool) -> str:
        job_id = task.job_id.strip()
        if task.check is not None and self.bash is None:
            raise ValueError("preflight check requires a bash sandbox")
        payload = {"check": task.check.model_dump()} if task.check is not None else None
        if isinstance(task, OnceSchedule):
            if task.run_at <= self.now():
                raise ValueError("run_at must be in the future")
            return self.add_once_job(job_id, task.run_at, task.prompt, payload, replace_existing=replace_existing)
        if isinstance(task, IntervalSchedule):
            return self.add_interval_job(
                job_id,
                seconds=task.interval_minutes * 60,
                prompt=task.prompt,
                payload=payload,
                replace_existing=replace_existing,
            )
        return self.add_cron_job(
            job_id,
            hour=task.hour,
            minute=task.minute,
            prompt=task.prompt,
            payload=payload,
            replace_existing=replace_existing,
        )

    def toolset(self) -> FunctionToolset:
        tools = FunctionToolset(instructions=SCHEDULE_TASK_INSTRUCTIONS)

        @tools.tool_plain
        async def schedule_task(task: DailySchedule | IntervalSchedule | OnceSchedule) -> dict:
            """Create a task with a self-contained prompt and optional preflight check command."""
            try:
                job_id = self.save_schedule(task, replace_existing=False)
            except ConflictingIdError:
                return {"created": False, "error": "Task name already exists. Ask before renaming."}
            except ValueError as exc:
                return {"created": False, "error": str(exc)}
            job = self._scheduler.get_job(job_id, jobstore=DEFAULT_JOBSTORE)
            result: dict = {"created": True, "job_id": job_id, "next_run_time": job.next_run_time.isoformat()}
            if self._push_devices is not None:
                result["web_push_devices"] = self._push_devices()
            return result

        return tools

    def remove_job(self, job_id: str, *, builtin: bool = False) -> None:
        jobstore = BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE
        self._scheduler.remove_job(job_id, jobstore=jobstore)
        self._callbacks.pop((jobstore, job_id), None)

    def list_jobs(self, *, builtin: bool | None = None) -> list[Job]:
        if builtin is None:
            return self._scheduler.get_jobs()
        return self._scheduler.get_jobs(BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE)
