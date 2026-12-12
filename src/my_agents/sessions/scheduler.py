import inspect
from datetime import datetime
from difflib import unified_diff
from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

from apscheduler.job import Job
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from my_agents.bus import EventBus, HeartbeatEvent, ScheduledTaskEvent

# Persist only the database identity, not the live bus or callback objects.
_services = WeakValueDictionary()


async def _fire(key, job_id, prompt, payload, use_callback):
    service = _services[key]
    if use_callback:
        result = service._callbacks[job_id]()
        if inspect.isawaitable(result):
            await result
    else:
        await service.bus.publish(ScheduledTaskEvent(job_id=job_id, prompt=prompt, payload=payload))


class AgentScheduler:
    def __init__(self, bus: EventBus, db_path: Path | None = None):
        self.bus = bus
        self._key = str(db_path.resolve()) if db_path else uuid4().hex
        self._callbacks = {}
        stores = {}
        if db_path:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            stores["default"] = SQLAlchemyJobStore(url=f"sqlite:///{db_path.resolve()}")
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

    def _add(self, job_id, trigger, prompt, payload, callback, replace_existing, **options):
        job = self._scheduler.add_job(
            _fire,
            trigger,
            id=job_id,
            replace_existing=replace_existing,
            args=(self._key, job_id, prompt, payload or {}, callback is not None),
            **options,
        )
        if callback is not None:
            self._callbacks[job_id] = callback
        else:
            self._callbacks.pop(job_id, None)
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
    ) -> str:
        return self._add(job_id, "cron", prompt, payload, callback, replace_existing, hour=hour, minute=minute)

    def add_interval_job(
        self, job_id: str, *, seconds: int, prompt="", payload=None, callback=None, replace_existing: bool = True
    ) -> str:
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        return self._add(job_id, "interval", prompt, payload, callback, replace_existing, seconds=seconds)

    def add_once_job(
        self, job_id: str, run_at: datetime, prompt: str, payload=None, *, replace_existing: bool = True
    ) -> str:
        return self._add(job_id, "date", prompt, payload, None, replace_existing, run_date=run_at)

    def remove_job(self, job_id: str) -> None:
        self._scheduler.remove_job(job_id)
        self._callbacks.pop(job_id, None)

    def list_jobs(self) -> list[Job]:
        return self._scheduler.get_jobs()


class HeartbeatMonitor:
    def __init__(self, bus: EventBus, check_fn, *, llm=None, model=""):
        self.bus, self.check_fn, self.llm, self.model = bus, check_fn, llm, model
        self._previous = None

    async def check_once(self) -> HeartbeatEvent | None:
        current = self.check_fn()
        if inspect.isawaitable(current):
            current = await current
        previous = self._previous
        if previous is None or current == previous:
            self._previous = current
            return None
        diff = "\n".join(unified_diff(previous.splitlines(), current.splitlines(), lineterm=""))
        summary = current
        if self.llm is not None:
            reply = await self.llm.chat(
                [{"role": "system", "content": "Summarize the change."}, {"role": "user", "content": diff}],
                model=self.model or None,
            )
            summary = reply.content
        event = HeartbeatEvent(summary=summary, diff=diff)
        await self.bus.publish(event)
        self._previous = current
        return event
