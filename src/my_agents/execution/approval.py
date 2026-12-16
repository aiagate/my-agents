import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from uuid import uuid4

from my_agents import recovery


@dataclass(frozen=True)
class ApprovalAction:
    task_id: str
    action_summary: str
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    request_id: str
    task_id: str
    action_summary: str
    reason: str = ""


class ApprovalGate:
    def __init__(
        self,
        on_request: Callable[[ApprovalRequest], Awaitable[None]] | None = None,
    ) -> None:
        self._on_request = on_request
        self.on_change: Callable[[], None] | None = None
        self._owners: dict[str, recovery.Checkpoint] = {}
        self._pending: dict[str, tuple[asyncio.Future[bool], ApprovalRequest]] = {}

    def pending_requests(self) -> list[ApprovalRequest]:
        return [request for future, request in self._pending.values() if not future.done()]

    async def request(self, action: ApprovalAction) -> bool:
        request_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        request = ApprovalRequest(
            request_id=request_id,
            task_id=action.task_id,
            action_summary=action.action_summary,
            reason=action.reason,
        )
        if owner := recovery.current.get():
            owner.save(approval=asdict(request))
            self._owners[request_id] = owner
        self._pending[request_id] = (future, request)
        try:
            if self._on_request is not None:
                await self._on_request(request)
            return await future
        finally:
            self._owners.pop(request_id, None)
            self._pending.pop(request_id, None)
            if self.on_change is not None:
                self.on_change()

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
            return await self.request(ApprovalAction(pending["task_id"], pending["action_summary"], pending["reason"]))
        return True

    def cancel_all(self) -> None:
        for future, _ in list(self._pending.values()):
            if not future.done():
                future.set_result(False)
        self._pending.clear()
