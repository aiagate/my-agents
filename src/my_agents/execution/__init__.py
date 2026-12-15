from typing import Protocol

from .cua import CuaRunner
from .models import BashResult, CuaAction, CuaResult


class BashExecutor(Protocol):
    async def execute(self, command: str, timeout_sec: int) -> BashResult: ...


__all__ = ["BashExecutor", "BashResult", "CuaAction", "CuaResult", "CuaRunner"]
