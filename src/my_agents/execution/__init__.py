from pathlib import Path
from typing import Protocol

from .cua import CuaRunner
from .models import BashResult, CuaAction, CuaResult


class BashExecutor(Protocol):
    @property
    def agent_workspace_path(self) -> Path: ...
    @property
    def agent_vault_path(self) -> Path | None: ...
    async def execute(self, command: str, timeout_sec: int) -> BashResult: ...


__all__ = ["BashExecutor", "BashResult", "CuaAction", "CuaResult", "CuaRunner"]
