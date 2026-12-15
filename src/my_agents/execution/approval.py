import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol
from uuid import uuid4

from my_agents import recovery
from my_agents.events.models import ApprovalRequestEvent, ApprovalResponseEvent

from .models import CuaAction


class ApprovalAction(Protocol):
    @property
    def task_id(self) -> str: ...
    @property
    def prompt(self) -> str: ...
    @property
    def metadata(self) -> dict[str, Any]: ...


class ApprovalGate:
    def __init__(
        self,
        publish: Callable[[ApprovalRequestEvent | ApprovalResponseEvent], Awaitable[None]],
        on_request: Callable[[ApprovalRequestEvent], Awaitable[None]] | None = None,
    ) -> None:
        self.publish = publish
        self._on_request = on_request
        self.on_change: Callable[[], None] | None = None
        self._owners: dict[str, recovery.Checkpoint] = {}
        self._pending: dict[str, tuple[asyncio.Future[bool], ApprovalRequestEvent]] = {}

    def pending_requests(self) -> list[ApprovalRequestEvent]:
        return [event for future, event in self._pending.values() if not future.done()]

    async def request(self, action: ApprovalAction) -> bool:
        request_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        event = ApprovalRequestEvent(
            request_id=request_id,
            task_id=action.task_id,
            action_summary=action.prompt,
            reason=str(action.metadata.get("reason", "")),
        )
        if owner := recovery.current.get():
            owner.save(approval=event.model_dump())
            self._owners[request_id] = owner
        self._pending[request_id] = (future, event)
        try:
            await self.publish(event)
            if self._on_request is not None:
                await self._on_request(event)
            return await future
        finally:
            self._owners.pop(request_id, None)
            self._pending.pop(request_id, None)
            if self.on_change is not None:
                self.on_change()

    async def respond(self, request_id: str, approved: bool) -> bool:
        resolved = self.resolve(request_id, approved)
        await self.publish(ApprovalResponseEvent(request_id=request_id, approved=approved))
        return resolved

    def resolve(self, request_id: str, approved: bool) -> bool:
        entry = self._pending.get(request_id)
        if entry is None or entry[0].done():
            return False
        if owner := self._owners.get(request_id):
            owner.save(approval=None, denied=not approved, decision=entry[1].action_summary)
        entry[0].set_result(approved)
        return True

    async def resume(self, owner: recovery.Checkpoint) -> bool:
        if owner.data.get("denied"):
            return False
        if pending := owner.data.get("approval"):
            return await self.request(
                CuaAction(pending["task_id"], pending["action_summary"], {"reason": pending["reason"]})
            )
        return True

    def cancel_all(self) -> None:
        for future, _ in list(self._pending.values()):
            if not future.done():
                future.set_result(False)
        self._pending.clear()
