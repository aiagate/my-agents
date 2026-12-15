"""Shared capabilities only. Each agent owns its run state and tool set."""

from dataclasses import dataclass
from typing import Any, Protocol

from pydantic_ai import FunctionToolset

from my_agents.config import Settings
from my_agents.execution import BashExecutor, CuaRunner

from .prompt import build_system_prompt, resolve_agent_paths
from .tool import execution_tools


class PromptNotes(Protocol):
    def read_prompt_notes(self, *, foreground: bool, proactive: bool = False) -> dict[str, str]: ...


@dataclass(frozen=True, slots=True)
class AgentHarness:
    settings: Settings
    bash: BashExecutor
    notes: PromptNotes | None = None
    cua: CuaRunner | None = None

    def tools(self) -> FunctionToolset:
        return execution_tools(self.bash, self.cua)

    def instructions(
        self, *, foreground: bool, can_dispatch: bool, proactive: bool = False, scheduled: bool = False
    ) -> str:
        # Re-read on every turn: the model or a batch may have edited the Vault.
        paths = resolve_agent_paths(self.bash, self.settings)
        notes = self.notes.read_prompt_notes(foreground=foreground, proactive=proactive) if self.notes else {}
        return build_system_prompt(
            *paths,
            notes=notes,
            foreground=foreground,
            can_dispatch=can_dispatch,
            proactive=proactive,
            scheduled=scheduled,
        )

    async def run_cua(self, task_id: str, prompt: str, metadata: dict[str, Any], timeout_sec: int) -> str:
        if self.cua is None:
            raise RuntimeError("CUA is not configured")
        return (await self.cua.run(task_id, prompt, metadata, timeout_sec=timeout_sec)).output
