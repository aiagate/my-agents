from pathlib import Path

import pytest

from my_agents.agents.harness import build_system_prompt
from my_agents.agents.harness.prompt import HEARTBEAT_SILENT, resolve_agent_paths
from my_agents.config import Settings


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
    assert f"Writable Vault paths: {vault}/00_inbox/, {vault}/01_handoffs/, and {vault}/USER.md" in base
    assert f"{vault}/10_memory/ and MEMORY.md are aggregation-only" in base
    assert "writable anywhere" not in base
    assert "dispatch_worker" in base
    assert "prune" in base
    assert "history.json" in base
    assert "Long-Term Memory Index" not in base
    assert "Extra" not in base

    isolated = build_system_prompt(workspace, vault, sandbox_mode="gvisor")
    assert "/workspace" in isolated
    assert "/vault" in isolated
    assert "/vault/00_inbox/" in isolated and "/vault/01_handoffs/" in isolated
    assert str(workspace) not in isolated
    assert str(vault) not in isolated

    apple = build_system_prompt(workspace, vault, sandbox_mode="apple_container")
    assert "/workspace" in apple and "/vault" in apple

    background = build_system_prompt(workspace, vault, sandbox_mode="gvisor", foreground=False)
    assert "dispatch_worker" not in background
    assert "prune" not in background
    assert "history.json" not in background
    assert "/vault/00_inbox/" in background

    with_memory = build_system_prompt(workspace, vault, memory_index="- note A", extra_instructions="Extra rules")
    assert "## Long-Term Memory Index\n- note A" in with_memory
    assert with_memory.index("Extra rules") < with_memory.index("Long-Term Memory Index")

    no_vault = build_system_prompt(workspace)
    assert "Obsidian Vault" not in no_vault
    assert "writable" not in no_vault


@pytest.mark.parametrize(
    ("foreground", "proactive", "expected"),
    [
        (True, False, ["SOUL", "IDENTITY", "AGENTS", "USER", "MEMORY"]),
        (True, True, ["SOUL", "IDENTITY", "AGENTS", "USER", "MEMORY", "PROACTIVE_PREFERENCES"]),
        (False, False, ["AGENTS", "TOOLS"]),
    ],
)
def test_prompt_keeps_notes_after_role_and_runtime(
    tmp_path: Path, foreground: bool, proactive: bool, expected: list[str]
) -> None:
    names = ["TOOLS", "USER", "MEMORY", "SOUL", "AGENTS", "IDENTITY", "PROACTIVE_PREFERENCES", "OTHER"]
    notes = {f"{name}.md": f"note-{name}" for name in names}
    prompt = build_system_prompt(
        tmp_path, notes=notes, foreground=foreground, proactive=proactive, memory_index="old index"
    )
    assert prompt.startswith("## Conversation" if foreground else "## Background work")
    assert ("agent_event" in prompt) is proactive
    assert "old index" not in prompt
    assert [line for line in prompt.splitlines() if line.startswith("note-")] == [f"note-{name}" for name in expected]
    assert prompt.index("Workspace:") < prompt.index("note-")


def test_resolve_agent_paths_prefers_the_sandbox_over_sandbox_mode(tmp_path: Path) -> None:
    host_workspace, host_vault = tmp_path / "workspace", tmp_path / "vault"
    # Settings claim local_dev, an injected sandbox reports mounts: the sandbox wins.
    settings = Settings(workspace_path=host_workspace, obsidian_vault_path=host_vault, sandbox_mode="local_dev")
    assert resolve_agent_paths(_MountSandbox(Path("/workspace"), Path("/vault")), settings) == (
        Path("/workspace"),
        Path("/vault"),
    )

    # A real host path is kept and an absent vault stays absent.
    assert resolve_agent_paths(_MountSandbox(host_workspace, None), settings) == (host_workspace, None)

    # No such properties (fakes, test doubles): fall back to settings.
    assert resolve_agent_paths(object(), settings) == (host_workspace, host_vault)
    isolated = settings.model_copy(update={"sandbox_mode": "gvisor"})
    assert resolve_agent_paths(object(), isolated) == (Path("/workspace"), Path("/vault"))
    injected = _MountSandbox(host_workspace, host_vault)
    assert str(host_workspace) in build_system_prompt(*resolve_agent_paths(injected, isolated))


def test_foreground_and_background_prompts_share_the_same_paths(tmp_path: Path) -> None:
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        sandbox_mode="local_dev",
    )
    workspace, vault = resolve_agent_paths(_MountSandbox(Path("/workspace"), Path("/vault")), settings)

    foreground = build_system_prompt(workspace, vault, sandbox_mode=settings.sandbox_mode)
    background = build_system_prompt(
        workspace, vault, sandbox_mode=settings.sandbox_mode, foreground=False, can_dispatch=False
    )

    for prompt in (foreground, background):
        assert "Workspace: /workspace" in prompt
        assert "Obsidian Vault: /vault" in prompt
        assert "Writable Vault paths: /vault/00_inbox/, /vault/01_handoffs/, and /vault/USER.md" in prompt
        assert str(tmp_path) not in prompt


def test_build_system_prompt_omits_delegation_without_dispatch_worker(tmp_path: Path) -> None:
    workspace, vault = tmp_path / "workspace", tmp_path / "vault"

    with_dispatch = build_system_prompt(workspace, vault)
    without_dispatch = build_system_prompt(workspace, vault, can_dispatch=False)

    assert "dispatch_worker" in with_dispatch
    assert "dispatch_worker" not in without_dispatch
    # History pruning is a foreground fact, not a delegation one.
    assert "history.json" in without_dispatch
    assert "prune" in without_dispatch


def test_prompt_labels_preferences_without_exposing_note_names(tmp_path: Path) -> None:
    prompt = build_system_prompt(
        tmp_path,
        proactive=True,
        notes={
            "SOUL.md": "# Personality\nFriendly",
            "PROACTIVE_PREFERENCES.md": "Only urgent updates",
        },
    )
    assert "## Personality\nFriendly" in prompt
    assert "## Proactive preferences\nOnly urgent updates" in prompt
    assert "SOUL.md" not in prompt and "PROACTIVE_PREFERENCES.md" not in prompt


def test_heartbeat_prompt_explains_quiet_checks_and_proactive_preferences(tmp_path: Path) -> None:
    prompt = build_system_prompt(
        tmp_path,
        proactive=True,
        heartbeat=True,
        notes={"PROACTIVE_PREFERENCES.md": "Only urgent updates"},
    )
    assert "periodic heartbeat" in prompt
    assert HEARTBEAT_SILENT in prompt
    assert "background event" not in prompt
    assert "## Proactive preferences\nOnly urgent updates" in prompt
    assert "Check list_workers before delegating work" in prompt
    assert "Do not ask the user a question" not in prompt
    assert "approval or missing information" in prompt
    assert "tool use alone does not require a report" in prompt
