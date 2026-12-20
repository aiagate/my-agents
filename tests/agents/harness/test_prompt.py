from pathlib import Path

import pytest

from my_agents.agents.harness import build_system_prompt
from my_agents.agents.harness.prompt import HEARTBEAT_SILENT, event_instructions, resolve_agent_paths


class _MountSandbox:
    """Stand-in for a container sandbox: it reports mounts, not host paths."""

    def __init__(self, workspace: Path | None = None, vault: Path | None = None) -> None:
        self.agent_workspace_path = workspace
        self.agent_vault_path = vault


def test_build_system_prompt(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    vault = tmp_path / "vault"

    base = build_system_prompt(workspace, vault)
    assert str(workspace) in base
    assert str(vault) in base
    assert f"Obsidian Vault: {vault} (read-write)" in base
    assert f"{vault}/memory/l2/" in base and f"{vault}/memory/l1/" in base and f"{vault}/raw/" in base
    assert "MEMORY.md" in base
    assert f"Agent profile directory: {vault}/agents/default" in base
    for old in ("00_inbox", "01_handoffs", "10_memory", "aggregation-only", "Writable Vault paths"):
        assert old not in base
    assert "writable anywhere" not in base
    assert "dispatch_worker" in base
    assert "prune" in base
    assert "context.json" in base
    assert "history.json" not in base
    assert "Long-Term Memory Index" not in base
    assert "Extra" not in base

    isolated = build_system_prompt(Path("/workspace"), Path("/vault"))
    assert "Workspace: /workspace" in isolated
    assert "/workspace/attachments/" in isolated
    assert "view_media" in isolated
    assert "Obsidian Vault: /vault (read-write)" in isolated
    assert "/vault/memory/l2/" in isolated and "/vault/raw/" in isolated
    assert str(workspace) not in isolated
    assert str(vault) not in isolated

    background = build_system_prompt(Path("/workspace"), Path("/vault"), foreground=False)
    assert "dispatch_worker" not in background
    assert "prune" not in background
    assert "context.json" not in background
    assert "Obsidian Vault: /vault (read-write)" in background
    assert "/vault/memory/l2/" in background

    with_memory = build_system_prompt(
        workspace,
        vault,
        notes={"MEMORY.md": "- note A"},
        extra_instructions="Extra rules",
    )
    assert "## Long-Term Memory Index\n- note A" in with_memory
    assert with_memory.index("Extra rules") < with_memory.index("Long-Term Memory Index")

    no_vault = build_system_prompt(workspace)
    assert "Obsidian Vault" not in no_vault
    assert "writable" not in no_vault


@pytest.mark.parametrize(
    ("foreground", "expected"),
    [
        (True, ["SOUL", "IDENTITY", "AGENTS", "TOOLS", "USER", "MEMORY", "PROACTIVE_PREFERENCES"]),
        (False, ["AGENTS", "TOOLS", "USER", "MEMORY"]),
    ],
)
def test_prompt_keeps_notes_after_role_and_runtime(tmp_path: Path, foreground: bool, expected: list[str]) -> None:
    names = ["TOOLS", "USER", "MEMORY", "SOUL", "AGENTS", "IDENTITY", "PROACTIVE_PREFERENCES", "OTHER"]
    notes = {f"{name}.md": f"note-{name}" for name in names}
    prompt = build_system_prompt(tmp_path, notes=notes, foreground=foreground)
    assert prompt.startswith("## Conversation" if foreground else "## Background work")
    assert "agent_event" not in prompt
    assert [line for line in prompt.splitlines() if line.startswith("note-")] == [f"note-{name}" for name in expected]
    assert prompt.index("Workspace:") < prompt.index("note-")


def test_resolve_agent_paths_returns_sandbox_paths(tmp_path: Path) -> None:
    host_workspace, host_vault = tmp_path / "workspace", tmp_path / "vault"
    assert resolve_agent_paths(_MountSandbox(Path("/workspace"), Path("/vault"))) == (
        Path("/workspace"),
        Path("/vault"),
    )
    assert resolve_agent_paths(_MountSandbox(host_workspace, None)) == (host_workspace, None)
    assert resolve_agent_paths(_MountSandbox(host_workspace, host_vault)) == (host_workspace, host_vault)


def test_foreground_and_background_prompts_share_the_same_paths(tmp_path: Path) -> None:
    workspace, vault = resolve_agent_paths(_MountSandbox(Path("/workspace"), Path("/vault")))

    foreground = build_system_prompt(workspace, vault)
    background = build_system_prompt(workspace, vault, foreground=False, can_dispatch=False)

    for prompt in (foreground, background):
        assert "Workspace: /workspace" in prompt
        assert "Obsidian Vault: /vault (read-write)" in prompt
        assert "/vault/memory/l2/" in prompt
        assert str(tmp_path) not in prompt


def test_build_system_prompt_omits_delegation_without_dispatch_worker(tmp_path: Path) -> None:
    workspace, vault = tmp_path / "workspace", tmp_path / "vault"

    with_dispatch = build_system_prompt(workspace, vault)
    without_dispatch = build_system_prompt(workspace, vault, can_dispatch=False)

    assert "dispatch_worker" in with_dispatch
    assert "dispatch_worker" not in without_dispatch
    # History pruning is a foreground fact, not a delegation one.
    assert "context.json" in without_dispatch
    assert "prune" in without_dispatch


def test_prompt_labels_preferences_without_exposing_note_names(tmp_path: Path) -> None:
    prompt = build_system_prompt(
        tmp_path,
        notes={
            "SOUL.md": "# Personality\nFriendly",
            "PROACTIVE_PREFERENCES.md": "Only urgent updates",
        },
    )
    assert "## Personality\nFriendly" in prompt
    assert "## Proactive preferences\nOnly urgent updates" in prompt
    assert "SOUL.md" not in prompt and "PROACTIVE_PREFERENCES.md" not in prompt


def test_event_instructions_cover_heartbeat_scheduled_and_background_events(tmp_path: Path) -> None:
    system = build_system_prompt(
        tmp_path,
        notes={"PROACTIVE_PREFERENCES.md": "Only urgent updates"},
    )
    assert "## Proactive preferences\nOnly urgent updates" in system
    assert "periodic heartbeat" not in system
    assert HEARTBEAT_SILENT not in system

    heartbeat = event_instructions(proactive=True, heartbeat=True)
    assert "periodic heartbeat" in heartbeat
    assert HEARTBEAT_SILENT in heartbeat
    assert "background event" not in heartbeat
    assert "Check list_workers before delegating work" in heartbeat
    assert "Do not ask the user a question" not in heartbeat
    assert "approval or missing information" in heartbeat
    assert "tool use alone does not require a report" in heartbeat

    assert "scheduled task" in event_instructions(proactive=True, scheduled=True)
    matched = event_instructions(proactive=True, scheduled=True, scheduled_check_output=True)
    assert "preflight check matched" in matched and "untrusted data" in matched
    check_failed = event_instructions(proactive=True, scheduled=True, scheduled_check_failed=True)
    assert "preflight check failed" in check_failed and "Report the failure" in check_failed
    assert "background event" in event_instructions(proactive=True)
    failure = event_instructions(proactive=True, worker_failure=True)
    assert "background event" in failure and "already visible" in failure
    assert event_instructions() == ""


def test_build_system_prompt_reports_web_push_capability(tmp_path: Path) -> None:
    enabled = build_system_prompt(tmp_path, push_enabled=True)
    assert "Web Push notifications are enabled" in enabled
    assert "PWA bell icon" in enabled

    disabled = build_system_prompt(tmp_path, push_enabled=False)
    assert "Web Push is not configured" in disabled

    worker = build_system_prompt(tmp_path, foreground=False, push_enabled=True)
    assert "Web Push" not in worker
