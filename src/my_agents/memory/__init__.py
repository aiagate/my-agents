"""Obsidian vault memory layer."""

from my_agents.memory.consolidation import (
    CONSOLIDATION_RESPONSE_FORMAT,
    ConsolidationReport,
    DailyConsolidationBatch,
)
from my_agents.memory.frontmatter import (
    NOTE_STATUSES,
    NOTE_TYPES,
    NoteDocument,
    NoteFrontMatter,
    NoteStatus,
    NoteType,
    parse_note,
    render_note,
)
from my_agents.memory.vault import (
    MAX_HANDOFF_LINES,
    VaultAdapter,
    VaultRole,
    init_vault,
)

__all__ = [
    "CONSOLIDATION_RESPONSE_FORMAT",
    "MAX_HANDOFF_LINES",
    "NOTE_STATUSES",
    "NOTE_TYPES",
    "ConsolidationReport",
    "DailyConsolidationBatch",
    "NoteDocument",
    "NoteFrontMatter",
    "NoteStatus",
    "NoteType",
    "VaultAdapter",
    "VaultRole",
    "init_vault",
    "parse_note",
    "render_note",
]
