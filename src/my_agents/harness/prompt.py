"""Minimal system prompt: workspace facts and an optional memory index."""

from pathlib import Path


def build_system_prompt(
    workspace_path: Path,
    vault_path: Path | None = None,
    memory_index: str = "",
    extra_instructions: str = "",
) -> str:
    lines = [
        "You are a helpful agent with access to tools.",
        f"Workspace: {workspace_path}",
    ]
    if vault_path is not None:
        lines.append(f"Obsidian Vault: {vault_path}")
    sections = ["\n".join(lines)]

    if memory_index.strip():
        sections.append(f"## Long-Term Memory Index\n{memory_index.strip()}")

    if extra_instructions.strip():
        sections.append(extra_instructions.strip())

    return "\n\n".join(sections)
