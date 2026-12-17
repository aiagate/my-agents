"""Obsidian-style memory layer: plain Markdown notes in a vault directory."""

from my_agents.memory.consolidation import ConsolidationReport, DailyConsolidation
from my_agents.memory.vault import MEMORY_INDEX_NAME, Vault, prompt_note_names, prompt_note_title

__all__ = [
    "MEMORY_INDEX_NAME",
    "ConsolidationReport",
    "DailyConsolidation",
    "Vault",
    "prompt_note_names",
    "prompt_note_title",
]
