import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4
from weakref import WeakValueDictionary

from apscheduler.job import Job
from apscheduler.jobstores.base import ConflictingIdError
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SkipValidation, TypeAdapter, ValidationError
from pydantic_ai import FunctionToolset

from my_agents.events.models import ScheduledTaskEvent
from my_agents.execution import BashExecutor
from my_agents.validation import NonEmpty, Timeout

_LOG = logging.getLogger(__name__)

SCHEDULE_TASK_INSTRUCTIONS = (
    "Use schedule_task to create, list_scheduled_tasks to list, update_scheduled_task to update, and "
    "delete_scheduled_task to delete scheduled tasks shared by conversation and workers. "
    "Task arguments use flat fields without a `type` key: daily {job_id, prompt, hour, minute?}, "
    "interval {job_id, prompt, interval_minutes}, or one-off {job_id, prompt, run_at ISO-8601 with timezone}. "
    'Example: schedule_task(task={"job_id": "朝の予定", "prompt": "今日の予定をまとめて", "hour": 8, "minute": 0}). '
    "Resolve relative dates in scheduler time unless specified. Clarify ambiguous times. "
    "schedule_task rejects an existing job_id; use update_scheduled_task for an existing task. "
    "update_scheduled_task takes {job_id, ...} and omits unchanged fields: pass prompt alone to preserve the "
    "existing trigger, preflight check and next run; it returns not found and never creates a task. "
    "delete_scheduled_task removes only user tasks by exact job_id. "
    "Follow the existing approval policy: request_approval before updating or deleting a task unless the user "
    "explicitly requested that exact change, and never approve yourself. "
    "Optional check={command, timeout_sec} runs in the bash sandbox before triggering: exit 0 with "
    "empty stdout skips the run, exit 0 with non-empty stdout triggers the task with stdout attached, "
    "and non-zero exit or timeout reports a failure. Only report success on created=true, updated=true or "
    "removed=true. Include the name and next_run_time with timezone. If web_push_devices is 0, mention PWA "
    "notification settings (bell icon). Explain failures and offer PWA settings for name conflicts."
)

_SCHEDULE_SHAPE_HINT = (
    "Use flat fields without `type`: daily {job_id, prompt, hour, minute?}; "
    "interval {job_id, prompt, interval_minutes}; one-off {job_id, prompt, run_at ISO-8601 with timezone}."
)
_MODEL_NAMES = {"DailySchedule", "IntervalSchedule", "OnceSchedule", "ScheduleUpdate", "ScheduleCheck"}

# User schedules live in the persistent (or memory) default store. Harness jobs
# live in a per-process memory store so re-registering them on startup can never
# replace or delete a user job that happens to share the id.
DEFAULT_JOBSTORE = "default"
BUILTIN_JOBSTORE = "builtin"

# Persist only the database identity, not the live bus or callback objects.
_services = WeakValueDictionary()


def is_builtin_job(job: Job) -> bool:
    return getattr(job, "_jobstore_alias", DEFAULT_JOBSTORE) == BUILTIN_JOBSTORE


def schedule_payload(job: Job) -> dict[str, Any]:
    next_run = getattr(job, "next_run_time", None)
    builtin = is_builtin_job(job)
    data: dict[str, Any] = {
        "job_id": job.id,
        "trigger": str(job.trigger),
        "next_run_time": next_run.isoformat() if next_run is not None else None,
        "builtin": builtin,
    }
    if not builtin and len(getattr(job, "args", ())) >= 4:
        prompt = job.args[2]
        payload = job.args[3]
        if isinstance(prompt, str):
            data["prompt"] = prompt
        if isinstance(payload, dict) and isinstance(payload.get("check"), dict):
            data["check"] = payload["check"]
    return data


def _validation_feedback(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return f"Invalid arguments. {_SCHEDULE_SHAPE_HINT}"
    error = errors[0]
    loc = ".".join(str(part) for part in error.get("loc", ()) if str(part) not in _MODEL_NAMES)
    msg = error.get("msg", "invalid value")
    detail = f"{loc}: {msg}" if loc else msg
    return f"Invalid arguments ({detail}). {_SCHEDULE_SHAPE_HINT}"


def _raw_task(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(value, dict):
        return None, f"Invalid arguments: task must be an object. {_SCHEDULE_SHAPE_HINT}"
    if "type" in value:
        return None, f"Invalid arguments: omit `type`. {_SCHEDULE_SHAPE_HINT}"
    return value, None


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


class ScheduleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: NonEmpty
    prompt: NonEmpty | None = None
    hour: Annotated[int, Field(strict=True, ge=0, le=23)] | None = None
    minute: Annotated[int, Field(strict=True, ge=0, le=59)] | None = None
    interval_minutes: Annotated[int, Field(strict=True, ge=1)] | None = None
    run_at: AwareDatetime | None = None
    check: ScheduleCheck | None = None


schedule_input = TypeAdapter(DailySchedule | IntervalSchedule | OnceSchedule)
ScheduleInput = SkipValidation[DailySchedule | IntervalSchedule | OnceSchedule]
ScheduleUpdateInput = SkipValidation[ScheduleUpdate]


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

    def update_schedule(self, update: ScheduleUpdate) -> str:
        job_id = update.job_id.strip()
        job = self._scheduler.get_job(job_id, jobstore=DEFAULT_JOBSTORE)
        if job is None:
            raise LookupError(f"no schedule: {job_id}")
        if len(job.args) < 4 or not isinstance(job.args[2], str):
            raise ValueError("schedule cannot be updated")
        fields = update.model_fields_set
        trigger_fields = {
            name for name in ("hour", "minute", "interval_minutes", "run_at") if getattr(update, name) is not None
        }
        if "minute" in trigger_fields and "hour" not in trigger_fields:
            raise ValueError("minute requires hour; pass hour (with optional minute), interval_minutes, or run_at")
        trigger_types = trigger_fields & {"hour", "interval_minutes", "run_at"}
        if len(trigger_types) > 1:
            raise ValueError("use only one of hour/minute, interval_minutes, or run_at")
        if not trigger_fields and update.prompt is None and "check" not in fields:
            raise ValueError("nothing to update; pass prompt, check, hour/minute, interval_minutes, or run_at")

        old_payload = job.args[3]
        payload = dict(old_payload) if isinstance(old_payload, dict) else {}
        prompt = update.prompt if update.prompt is not None else job.args[2]
        if "check" in fields:
            if update.check is None:
                payload.pop("check", None)
            else:
                if self.bash is None:
                    raise ValueError("preflight check requires a bash sandbox")
                payload["check"] = update.check.model_dump()

        if trigger_types:
            raw_check = payload.get("check")
            check = ScheduleCheck.model_validate(raw_check) if isinstance(raw_check, dict) else None
            if update.hour is not None:
                task: DailySchedule | IntervalSchedule | OnceSchedule = DailySchedule(
                    job_id=job_id,
                    prompt=prompt,
                    hour=update.hour,
                    minute=update.minute or 0,
                    check=check,
                )
            elif update.interval_minutes is not None:
                task = IntervalSchedule(
                    job_id=job_id,
                    prompt=prompt,
                    interval_minutes=update.interval_minutes,
                    check=check,
                )
            else:
                assert update.run_at is not None
                task = OnceSchedule(job_id=job_id, prompt=prompt, run_at=update.run_at, check=check)
            return self.save_schedule(task, replace_existing=True)

        args = list(job.args)
        args[2] = prompt
        args[3] = payload or None
        self._scheduler.modify_job(job_id, jobstore=DEFAULT_JOBSTORE, args=tuple(args))
        return job_id

    def delete_schedule(self, job_id: str) -> bool:
        requested = job_id.strip()
        if not requested or self._scheduler.get_job(requested, jobstore=DEFAULT_JOBSTORE) is None:
            return False
        self.remove_job(requested)
        return True

    def schedule_payloads(self, *, builtin: bool | None = None) -> list[dict[str, Any]]:
        return [schedule_payload(job) for job in self.list_jobs(builtin=builtin)]

    def toolset(self) -> FunctionToolset:
        tools = FunctionToolset(instructions=SCHEDULE_TASK_INSTRUCTIONS)

        @tools.tool_plain
        async def schedule_task(task: ScheduleInput) -> dict:
            """Create a scheduled task with a self-contained prompt and optional preflight check.

            `task` uses flat fields without `type`, for example:
            schedule_task(task={"job_id": "朝の予定", "prompt": "今日の予定をまとめて", "hour": 8, "minute": 0}).
            interval uses {"job_id": "巡回", "prompt": "新着を確認して", "interval_minutes": 30};
            one-off uses {"job_id": "会議", "prompt": "準備をして", "run_at": "2026-12-20T09:00:00+09:00"}.
            Optional check is {"command": "python3 /workspace/check.py", "timeout_sec": 30}. Duplicate names are
            rejected; use update_scheduled_task for an existing task. Success returns
            {created: true, job_id, next_run_time}; failure returns {created: false, error}.
            """
            raw, error = _raw_task(task)
            if error is not None:
                return {"created": False, "error": error}
            try:
                parsed = schedule_input.validate_python(raw)
            except ValidationError as exc:
                return {"created": False, "error": _validation_feedback(exc)}
            try:
                job_id = self.save_schedule(parsed, replace_existing=False)
            except ConflictingIdError:
                return {
                    "created": False,
                    "error": (
                        "Task name already exists. Use update_scheduled_task for the existing task "
                        "or ask before renaming."
                    ),
                }
            except ValueError as exc:
                return {"created": False, "error": str(exc)}
            job = self._scheduler.get_job(job_id, jobstore=DEFAULT_JOBSTORE)
            result: dict = {"created": True, "job_id": job_id, "next_run_time": job.next_run_time.isoformat()}
            if self._push_devices is not None:
                result["web_push_devices"] = self._push_devices()
            return result

        @tools.tool_plain
        async def list_scheduled_tasks() -> list[dict[str, Any]]:
            """List user-created scheduled tasks with job_id, trigger, next_run_time, prompt and optional check."""
            return self.schedule_payloads(builtin=False)

        @tools.tool_plain
        async def update_scheduled_task(task: ScheduleUpdateInput) -> dict:
            """Update an existing scheduled task without creating a new one.

            `task` uses flat fields; never include `type`. Example:
            update_scheduled_task(task={"job_id": "朝の予定", "prompt": "新しい指示"}).
            Omitted fields stay unchanged, so passing prompt alone
            preserves the existing trigger, preflight check and next run time. Optional hour/minute,
            interval_minutes or run_at replace the trigger; check replaces or clears (null) the check. Success
            returns {updated: true, ...schedule fields}; failure returns {updated: false, error}. A missing
            task is reported and never created.
            """
            raw, error = _raw_task(task)
            if error is not None:
                return {"updated": False, "error": error}
            try:
                update = ScheduleUpdate.model_validate(raw)
            except ValidationError as exc:
                return {"updated": False, "error": _validation_feedback(exc)}
            try:
                job_id = self.update_schedule(update)
            except LookupError:
                return {
                    "updated": False,
                    "error": (
                        f"Task not found: {update.job_id}. Use list_scheduled_tasks first; updates never create tasks."
                    ),
                }
            except ValueError as exc:
                return {"updated": False, "error": str(exc)}
            job = self._scheduler.get_job(job_id, jobstore=DEFAULT_JOBSTORE)
            if job is None:
                return {"updated": False, "error": f"Task not found: {job_id}"}
            return {"updated": True, **schedule_payload(job)}

        @tools.tool_plain
        async def delete_scheduled_task(job_id: str) -> dict:
            """Delete one user-created scheduled task by exact job_id.

            Success returns {removed: true, job_id}; missing tasks return {removed: false, error} without changes.
            Built-in tasks are not listed or deleted. Follow the existing approval policy before deleting.
            """
            requested = job_id.strip()
            if not requested:
                return {"removed": False, "error": "job_id is required. Use list_scheduled_tasks to check names."}
            if not self.delete_schedule(requested):
                return {
                    "removed": False,
                    "error": f"Task not found: {job_id}. Use list_scheduled_tasks to check names.",
                }
            return {"removed": True, "job_id": requested}

        return tools

    def remove_job(self, job_id: str, *, builtin: bool = False) -> None:
        jobstore = BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE
        self._scheduler.remove_job(job_id, jobstore=jobstore)
        self._callbacks.pop((jobstore, job_id), None)

    def list_jobs(self, *, builtin: bool | None = None) -> list[Job]:
        if builtin is None:
            return self._scheduler.get_jobs()
        return self._scheduler.get_jobs(BUILTIN_JOBSTORE if builtin else DEFAULT_JOBSTORE)
