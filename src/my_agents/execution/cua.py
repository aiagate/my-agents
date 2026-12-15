import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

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
            browser = isinstance(self.backend, Browser)
            if browser or not self.auto_approve:
                if self.gate is None:
                    raise RuntimeError("CUA approval required but no gate configured")
                request = action
                if browser:
                    notice = (
                        "専用 Chrome で操作し、表示中の操作要素の名前や本文を"
                        "設定先の AI モデルに送信します。公開ページ専用です。"
                    )
                    request = CuaAction(task_id, f"{notice}\n{prompt}", action.metadata)
                if not await self.gate.request(request):
                    raise PermissionError("CUA action denied")
            return await self.backend(action)
