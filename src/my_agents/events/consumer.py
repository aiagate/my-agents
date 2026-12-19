"""Deliver persisted events and record the outcome independently of the handler."""

import asyncio
from collections.abc import Awaitable, Callable

from my_agents import timing
from my_agents.events.models import Event, WorkerCompletedEvent

from .store import EventBus


class EventConsumer:
    def __init__(self, bus: EventBus, handle_event: Callable[[Event], Awaitable[object]]):
        self.bus = bus
        self.handle_event = handle_event
        self.on_error: Callable[[str, BaseException], None] | None = None
        self._consumer: asyncio.Task | None = None
        self._handlers: set[asyncio.Task] = set()

    async def _process(self, event):
        fields = {
            "request_id": timing.public_id(event.event_id),
            "event_type": event.event_type,
            "worker_id": timing.public_id(event.task_id) if isinstance(event, WorkerCompletedEvent) else None,
        }
        with timing.measure("event_handle", **fields) as item:
            try:
                await self.bus.mark_in_progress(event.event_id)
                await self.handle_event(event)
            except Exception as exc:
                item.mark("error")
                if self.on_error:
                    self.on_error("event_failed", exc)
                await self.bus.mark_failed(event.event_id)
            else:
                await self.bus.mark_processed(event.event_id)

    async def _consume(self):
        while True:
            event = await self.bus.next_event()
            task = asyncio.Task(self._process(event), loop=asyncio.get_running_loop(), eager_start=True)
            self._handlers.add(task)
            task.add_done_callback(self._handlers.discard)

    async def start(self) -> None:
        if self._consumer is None:
            # Acquire the foreground lock for the interrupted turn before accepting new requests.
            self._consumer = asyncio.Task(self._consume(), loop=asyncio.get_running_loop(), eager_start=True)

    async def stop(self) -> None:
        if self._consumer is not None:
            tasks = [self._consumer, *self._handlers]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._consumer = None
