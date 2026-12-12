import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from my_agents.bus.events import ApprovalRequestEvent
from my_agents.bus.store import EventBus

from .models import CuaAction, CuaResult


class ApprovalGate:
    def __init__(
        self,
        bus: EventBus,
        on_request: Callable[[ApprovalRequestEvent], Awaitable[None]] | None = None,
    ) -> None:
        self.bus = bus
        self._on_request = on_request
        self._pending: dict[str, tuple[asyncio.Future[bool], ApprovalRequestEvent]] = {}

    def pending_requests(self) -> list[ApprovalRequestEvent]:
        return [event for future, event in self._pending.values() if not future.done()]

    async def request(self, action: CuaAction) -> bool:
        request_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        event = ApprovalRequestEvent(
            request_id=request_id, task_id=action.task_id, action_summary=action.prompt,
            reason=str(action.metadata.get("reason", "")),
        )
        self._pending[request_id] = (future, event)
        try:
            await self.bus.publish(event)
            if self._on_request is not None:
                await self._on_request(event)
            return await future
        finally:
            self._pending.pop(request_id, None)

    def resolve(self, request_id: str, approved: bool) -> bool:
        entry = self._pending.get(request_id)
        if entry is None or entry[0].done():
            return False
        entry[0].set_result(approved)
        return True

    def cancel_all(self) -> None:
        for future, _ in list(self._pending.values()):
            if not future.done():
                future.set_result(False)
        self._pending.clear()


async def _stub(action: CuaAction) -> CuaResult:
    return CuaResult(output=f"CUA stub (no action executed): {action.prompt}")


class CuaRunner:
    def __init__(self, gate: ApprovalGate | None = None,
                 backend: Callable[[CuaAction], Awaitable[CuaResult]] | None = None,
                 auto_approve: bool = True, timeout_sec: int = 600) -> None:
        self.gate = gate
        self.backend = _stub if backend is None else backend
        self.auto_approve = auto_approve
        self.timeout_sec = timeout_sec

    async def run(self, task_id: str, prompt: str, metadata: dict[str, Any] | None = None,
                  timeout_sec: int | None = None) -> CuaResult:
        action = CuaAction(task_id, prompt, dict(metadata or {}))
        policy = action.metadata.get("approval")
        if policy == "block":
            raise PermissionError("CUA action blocked")
        async with asyncio.timeout(self.timeout_sec if timeout_sec is None else timeout_sec):
            if policy == "require" or (policy != "allow" and not self.auto_approve):
                if self.gate is None:
                    raise RuntimeError("CUA approval required but no gate configured")
                if not await self.gate.request(action):
                    raise PermissionError("CUA action denied")
            return await self.backend(action)
