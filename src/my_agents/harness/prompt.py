"""Environment-spec system prompt for the thin harness (facts only, ~200 words)."""

from pathlib import Path


def build_env_prompt(
    workspace_path: Path,
    history_path: Path,
    vault_path: Path | None = None,
    *,
    dispatch_enabled: bool = False,
    dispatch_command: str | None = None,
) -> str:
    vault_line = (
        f"Obsidian Vault: {vault_path}\n"
        "The Vault is mounted at that path with these write boundaries:\n"
        if vault_path is not None
        else "Obsidian Vault: none mounted in this session, so Vault writes are "
        "unavailable.\nThe mount contract when present is:\n"
    )
    cmd = dispatch_command or "python3 /opt/my-agents/dispatch.py"
    dispatch_line = (
        "Background work: for long investigations or delegation, the dispatch CLI "
        "is available through Bash:\n"
        f'{cmd} --kind research --prompt "<task>" --timeout-sec <sec>\n'
        "It records dispatch requests under .dispatch/ in the workspace."
        if dispatch_enabled
        else ""
    )
    return (
        "Execution environment: a sandboxed Bash shell.\n\n"
        f"Workspace: {workspace_path}\n"
        "All commands run with this as the working directory.\n\n"
        "Tool: execute_bash(command, timeout_sec) is the only available tool. "
        "Its command argument is a shell string; timeout_sec is a positive integer "
        "chosen per call, with no default.\n\n"
        f"History file: {history_path}\n"
        "The conversation history is an OpenAI-format JSON array on disk at this "
        "path, reloaded from disk on every turn, so external edits are visible "
        "immediately. Pruning is manual: stale tool output and redundant messages "
        "are removed by editing this file, which keeps the top-level value a valid "
        "JSON array. Pruning history.json trims assistant tool_calls together with "
        "their matching tool results, or shortens only the tool content, so each "
        "tool-call/result pair stays complete.\n\n"
        f"{vault_line}"
        "- 00_inbox/ is append-only (existing files are not editable); unmerged notes "
        "here feed daily consolidation into 10_memory/ and MEMORY.md.\n"
        "- 01_handoffs/ accepts direct writes for short-term work snapshots, at most "
        "40 lines per file.\n"
        "- 10_memory/ and MEMORY.md are read-only.\n\n"
        f"{dispatch_line}"
    ).strip()


def compose_system_prompt(env_prompt: str, memory_md: str | None = None) -> str:
    if memory_md is None or not memory_md.strip():
        return env_prompt
    return (
        f"{env_prompt}\n\n## Long-Term Memory Index (MEMORY.md - Read-Only)\n"
        f"{memory_md.strip()}"
    )
