"""Thin harness primitives: tool registry, prompt, history and meter."""

import json
from pathlib import Path

import pytest

from my_agents.config import Settings
from my_agents.harness import (
    HistoryStore,
    ResourceMeter,
    ToolRegistry,
    bash_tool_spec,
    build_system_prompt,
    parse_bash_arguments,
)
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.llm import TokenUsage


class _MountSandbox:
    """Stand-in for a container sandbox: it reports mounts, not host paths."""

    def __init__(self, workspace: Path | None = None, vault: Path | None = None) -> None:
        self.agent_workspace_path = workspace
        self.agent_vault_path = vault


@pytest.mark.anyio
async def test_registry_executes_sync_and_async_handlers() -> None:
    registry = ToolRegistry()

    def sync_handler(args):
        return {"mode": "sync", "value": args["value"]}

    async def async_handler(args):
        return f"async:{args['value']}"

    registry.register("sync", "sync tool", {"type": "object"}, sync_handler)
    registry.register("async", "async tool", {"type": "object"}, async_handler)

    assert registry.has("sync")
    assert registry.list_names() == ["sync", "async"]
    specs = registry.get_tool_specs()
    assert [spec["function"]["name"] for spec in specs] == ["sync", "async"]
    assert specs[0]["function"]["parameters"] == {"type": "object"}

    assert await registry.execute("sync", {"value": 1}) == {"mode": "sync", "value": 1}
    assert await registry.execute("sync", json.dumps({"value": 2})) == {"mode": "sync", "value": 2}
    assert await registry.execute("async", {"value": 3}) == "async:3"

    with pytest.raises(KeyError):
        await registry.execute("missing", {})

    registry.unregister("sync")
    assert not registry.has("sync")
    registry.unregister("sync")  # idempotent


def test_bash_tool_spec_and_parse_arguments() -> None:
    spec = bash_tool_spec()
    assert spec["function"]["name"] == "execute_bash"
    assert spec["function"]["parameters"]["required"] == ["command", "timeout_sec"]

    assert parse_bash_arguments({"command": "ls", "timeout_sec": 120}) == ("ls", 120)
    assert parse_bash_arguments('{"command": "ls", "timeout_sec": 5}') == ("ls", 5)
    assert parse_bash_arguments({"command": "ls", "timeout_sec": 5, "extra": True}) == ("ls", 5)
    assert parse_bash_arguments({"command": "ls", "timeout_sec": 86_400 * 30}) == (
        "ls",
        86_400 * 30,
    )

    with pytest.raises(ValueError):
        parse_bash_arguments({"command": "ls"})
    with pytest.raises(ValueError):
        parse_bash_arguments({"command": "   ", "timeout_sec": 5})
    for bad in (0, -1, True, False, 1.5, "5", None):
        with pytest.raises(ValueError):
            parse_bash_arguments({"command": "ls", "timeout_sec": bad})


def test_build_system_prompt(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    vault = tmp_path / "vault"

    base = build_system_prompt(workspace, vault)
    assert str(workspace) in base
    assert str(vault) in base
    assert f"Writable Vault paths: {vault}/00_inbox/ and {vault}/01_handoffs/" in base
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
        assert "Writable Vault paths: /vault/00_inbox/ and /vault/01_handoffs/" in prompt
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


def test_sibling_workspaces_keep_separate_history_backups(tmp_path: Path) -> None:
    first = HistoryStore(tmp_path / "first" / "history.json")
    second = HistoryStore(tmp_path / "second" / "history.json")
    first.save([{"role": "user", "content": "first"}])
    assert second.load() == []
    assert first.backup_path != second.backup_path
    assert first.backup_path.parent == tmp_path


def test_history_store_lifecycle(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "nested" / "history.json")

    assert store.load() == []

    store.save([{"role": "user", "content": "hi"}])
    assert store.load() == [{"role": "user", "content": "hi"}]

    store.append({"role": "assistant", "content": "hello"})
    assert [m["role"] for m in store.load()] == ["user", "assistant"]

    store.clear()
    assert store.load() == []
    assert store.path.exists()


def test_resource_meter_records_and_formats() -> None:
    meter = ResourceMeter(max_tokens=1000, input_cost_per_1m=1.0, output_cost_per_1m=2.0)

    meter.record(TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500))
    assert meter.used_tokens == 1500
    assert meter.total_cost == pytest.approx(0.002)

    meter.record_usage(2000, 0)
    assert meter.used_tokens == 2000
    assert meter.total_cost == pytest.approx(0.004)

    text = meter.format(elapsed_sec=1.25)
    assert "Context: 2000/1000 tokens" in text
    assert "Cost: $0.0040" in text
    assert "Elapsed: 1.2s" in text
