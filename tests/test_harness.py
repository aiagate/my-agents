"""Thin harness primitives: tool registry, prompt, history and meter."""

import json
from pathlib import Path

import pytest

from my_agents.harness import (
    HistoryStore,
    ResourceMeter,
    ToolRegistry,
    bash_tool_spec,
    build_system_prompt,
    parse_bash_arguments,
)
from my_agents.llm import TokenUsage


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
    assert spec["function"]["parameters"]["required"] == ["command"]

    assert parse_bash_arguments({"command": "ls"}) == ("ls", 120)
    assert parse_bash_arguments('{"command": "ls", "timeout_sec": 5}') == ("ls", 5)
    assert parse_bash_arguments({"command": "ls", "timeout_sec": 5, "extra": True}) == ("ls", 5)
    assert parse_bash_arguments({"command": "ls"}, default_timeout_sec=30) == ("ls", 30)

    with pytest.raises(ValueError):
        parse_bash_arguments({"command": "   "})
    with pytest.raises(ValueError):
        parse_bash_arguments({"command": "ls", "timeout_sec": 0})


def test_build_system_prompt(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    vault = tmp_path / "vault"

    base = build_system_prompt(workspace, vault)
    assert str(workspace) in base
    assert str(vault) in base
    assert "Long-Term Memory Index" not in base
    assert "Extra" not in base

    with_memory = build_system_prompt(workspace, vault, memory_index="- note A", extra_instructions="Extra rules")
    assert "## Long-Term Memory Index\n- note A" in with_memory
    assert with_memory.endswith("Extra rules")

    no_vault = build_system_prompt(workspace)
    assert "Obsidian Vault" not in no_vault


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
