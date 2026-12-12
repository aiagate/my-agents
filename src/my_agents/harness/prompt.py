"""Minimal system prompt: workspace facts, write boundaries and an optional memory index."""

from pathlib import Path

from my_agents.config import SandboxMode

_ISOLATED_MODES: tuple[str, ...] = ("gvisor", "apple_container")


def resolve_agent_paths(sandbox, settings) -> tuple[Path, Path | None]:
    """The paths the model can actually reach, preferring what the live sandbox reports.

    Container sandboxes answer with their mounts (/workspace, /vault), so deciding from
    `settings.sandbox_mode` alone mislabels an injected sandbox. A sandbox that exposes
    no such properties (test doubles, fakes) falls back to the settings.
    """
    workspace = getattr(sandbox, "agent_workspace_path", None)
    if not isinstance(workspace, Path):
        if settings.sandbox_mode in _ISOLATED_MODES:
            return Path("/workspace"), Path("/vault") if settings.obsidian_vault_path is not None else None
        workspace = settings.workspace_path
    if not hasattr(sandbox, "agent_vault_path"):
        return workspace, settings.obsidian_vault_path
    return workspace, sandbox.agent_vault_path


def build_system_prompt(
    workspace_path: Path,
    vault_path: Path | None = None,
    memory_index: str = "",
    extra_instructions: str = "",
    *,
    sandbox_mode: SandboxMode = "local_dev",
    foreground: bool = True,
    can_dispatch: bool = True,
) -> str:
    """Describe the paths the model can act on, and only the tools it actually has.

    Isolated sandboxes (gvisor/apple_container) expose mounts, not host paths, so the
    real paths are never leaked. `foreground` gates history pruning; delegation is
    mentioned only when `dispatch_worker` was actually registered, and background
    workers have neither a shared history file nor dispatch_worker.
    """
    isolated = sandbox_mode in _ISOLATED_MODES
    workspace_label = "/workspace" if isolated else str(workspace_path)

    lines = ["You are a helpful agent with access to tools."]
    if isolated:
        lines.append("You run inside an isolated sandbox; the paths below are inside it.")
    lines.append(f"Workspace: {workspace_label}")
    if vault_path is not None:
        vault_label = "/vault" if isolated else str(vault_path)
        lines.append(f"Obsidian Vault: {vault_label}")
        lines.append("Vault notes are free-form Markdown; you may read any note.")
        lines.append(f"Writable Vault paths: {vault_label}/00_inbox/ and {vault_label}/01_handoffs/.")
        lines.append(
            f"{vault_label}/10_memory/ and MEMORY.md are aggregation-only (not writable);"
            " the consolidation batch maintains them."
        )
    if foreground:
        lines.append(
            f"History is an OpenAI-format JSON array at {workspace_label}/history.json;"
            " prune stale tool output yourself, removing each tool call together with its matching result."
        )
        if can_dispatch:
            lines.append("Delegate long investigations and long-running work to a background worker (dispatch_worker).")
    sections = ["\n".join(lines)]

    if memory_index.strip():
        sections.append(f"## Long-Term Memory Index\n{memory_index.strip()}")

    if extra_instructions.strip():
        sections.append(extra_instructions.strip())

    return "\n\n".join(sections)
