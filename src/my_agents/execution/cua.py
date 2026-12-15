import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from my_agents import recovery
from my_agents.execution.approval import ApprovalGate

from .browser import Browser
from .models import CuaAction, CuaResult


async def _stub(action: CuaAction) -> CuaResult:
    return CuaResult(output=f"CUA stub (no action executed): {action.prompt}")


def parse_cua_timeout_sec(value: Any) -> int:
    """Validate a per-call timeout: any positive integer, no fixed ceiling."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("timeout_sec must be a positive integer")
    return value


class CuaRunner:
    def __init__(
        self,
        gate: ApprovalGate | None = None,
        backend: Callable[[CuaAction], Awaitable[CuaResult]] | None = None,
        *,
        auto_approve: bool = False,
    ) -> None:
        self.gate = gate
        self.backend = _stub if backend is None else backend
        self.auto_approve = auto_approve

    async def run(
        self,
        task_id: str,
        prompt: str,
        metadata: dict[str, Any] | None = None,
        *,
        timeout_sec: int,
    ) -> CuaResult:
        timeout_sec = parse_cua_timeout_sec(timeout_sec)
        action = CuaAction(task_id, prompt, dict(metadata or {}))
        # Metadata can only tighten the policy; it can never skip or weaken it.
        if action.metadata.get("approval") == "block":
            raise PermissionError("CUA action blocked")
        async with asyncio.timeout(timeout_sec):
            owner = recovery.current.get()
            if isinstance(self.backend, Browser):
                if owner and owner.data.get("approval") and (not self.gate or not await self.gate.resume(owner)):
                    raise PermissionError("CUA action denied")
                return await self.backend(action, self.gate)
            # An opaque backend cannot inspect the result of a previous call.
            uncertain = owner and owner.data.get("backend_started")
            request = action
            if uncertain:
                request = CuaAction(
                    task_id, "Previous outcome unknown. Confirm before retrying: " + prompt, action.metadata
                )
            if not self.auto_approve or uncertain or (owner and owner.data.get("approval")):
                if self.gate is None:
                    raise RuntimeError("CUA approval required but no gate configured")
                if not await self.gate.request(request):
                    raise PermissionError("CUA action denied")
            if owner:
                owner.save(backend_started=True)
            result = await self.backend(action)
            if owner:
                owner.save(backend_started=False)
            return result
