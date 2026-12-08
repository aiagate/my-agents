"""Tests for the thin harness (prompt, meter, history file, single tool)."""

import json
from pathlib import Path
from typing import Any

import pytest

from my_agents.harness import (
    EXECUTE_BASH_TOOL_SPEC,
    HistoryStore,
    ResourceMeter,
    build_env_prompt,
    compose_system_prompt,
    dispatch_tool_call,
    get_tool_specs,
    validate_chat_history,
)
from my_agents.llm import ToolCall
from my_agents.result import AppError, Err, Ok, Result


def _message(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "content": content}


def _assistant_calls(*call_ids: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "execute_bash", "arguments": "{}"},
            }
            for call_id in call_ids
        ],
    }


def _tool_message(call_id: str, content: str = "ok") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def execute(self, command: str, timeout_sec: int) -> Result[str, AppError]:
        self.calls.append((command, timeout_sec))
        return Ok(f"{command}:{timeout_sec}")


@pytest.mark.parametrize("vault", [Path("/vault"), None])
@pytest.mark.parametrize("dispatch_enabled", [False, True])
def test_env_prompt_is_short_english_environment_spec(
    vault: Path | None, dispatch_enabled: bool
) -> None:
    text = build_env_prompt(
        Path("/workspace"),
        Path("/workspace/history.json"),
        vault,
        dispatch_enabled=dispatch_enabled,
    )

    assert 150 <= len(text.split()) <= 230
    assert text.isascii()
    for fact in (
        "/workspace",
        "/workspace/history.json",
        "execute_bash(command, timeout_sec)",
        "00_inbox/",
        "daily consolidation",
        "01_handoffs/",
        "short-term",
        "10_memory/",
        "MEMORY.md",
        "JSON array",
        "tool_calls",
        "tool-call/result pair",
    ):
        assert fact in text
    if vault is None:
        assert "none mounted" in text
    else:
        assert str(vault) in text
    if dispatch_enabled:
        assert "dispatch.py" in text
        assert ".dispatch/" in text
        assert "--kind" in text
        assert "--prompt" in text
        assert "--timeout-sec" in text
        assert "--task" not in text
    else:
        assert "dispatch.py" not in text
        assert ".dispatch/" not in text
    lowered = text.lower()
    for forbidden in ("auto-compaction", "summarize", "always", "never", "workflow"):
        assert forbidden not in lowered


def test_env_prompt_without_dispatch_omits_command() -> None:
    text = build_env_prompt(
        Path("/workspace"), Path("/workspace/history.json"), dispatch_enabled=False
    )

    assert "dispatch.py" not in text
    assert "Background work" not in text


def test_env_prompt_uses_custom_dispatch_command() -> None:
    text = build_env_prompt(
        Path("/workspace"),
        Path("/workspace/history.json"),
        Path("/vault"),
        dispatch_enabled=True,
        dispatch_command="python3 /custom/dispatch.py",
    )

    assert "python3 /custom/dispatch.py --kind research --prompt" in text
    assert "--timeout-sec" in text
    assert "--task" not in text
    assert 150 <= len(text.split()) <= 230


def test_compose_system_prompt_without_memory_returns_env_prompt() -> None:
    env_prompt = build_env_prompt(Path("/workspace"), Path("/workspace/history.json"))

    assert compose_system_prompt(env_prompt) == env_prompt
    assert compose_system_prompt(env_prompt, "") == env_prompt
    assert compose_system_prompt(env_prompt, "   \n") == env_prompt


def test_compose_system_prompt_injects_memory_md() -> None:
    composed = compose_system_prompt("ENV", "  - rule one\n- rule two  ")

    assert composed.startswith("ENV\n\n")
    assert "## Long-Term Memory Index (MEMORY.md - Read-Only)" in composed
    assert composed.endswith("- rule one\n- rule two")


def test_resource_meter_format_is_exact() -> None:
    meter = ResourceMeter(
        max_tokens=128000, input_cost_per_1m=10.0, output_cost_per_1m=25.0
    )
    meter.record_usage(1000, 200, total_tokens=1200)

    assert meter.format(elapsed_sec=2.5) == (
        "Context: 1200/128000 tokens | Cost: $0.0150 | Elapsed: 2.5s"
    )


def test_resource_meter_falls_back_to_prompt_plus_completion() -> None:
    meter = ResourceMeter(max_tokens=100)
    meter.record_usage(30, 12)

    assert meter.used_tokens == 42
    assert meter.format(elapsed_sec=0.0) == (
        "Context: 42/100 tokens | Cost: $0.0000 | Elapsed: 0.0s"
    )
    assert meter.format().startswith("Context: 42/100 tokens | Cost: $0.0000 | ")


def test_history_missing_file_loads_empty(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.json")

    result = store.load()

    assert isinstance(result, Ok)
    assert result.value == []
    assert not store.path.exists()


def test_default_backup_path_is_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = HistoryStore(workspace / "history.json")

    assert store.path == workspace / "history.json"
    assert store.backup_path == tmp_path / ".history.json.bak"
    assert store.backup_path.parent == tmp_path


def test_default_backup_for_bare_relative_path_is_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = HistoryStore(Path("history.json"))

    expected = tmp_path.parent / ".history.json.bak"
    assert store.backup_path.resolve() == expected.resolve()


def test_explicit_backup_path_is_used(tmp_path: Path) -> None:
    backup = tmp_path / "backup" / "history.bak"
    store = HistoryStore(tmp_path / "history.json", backup_path=backup)

    assert store.backup_path == backup


def test_history_save_round_trip_and_backup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]

    assert isinstance(store.save(first), Ok)
    assert json.loads(store.path.read_text(encoding="utf-8")) == first
    # The very first sendable save is already a usable backup.
    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == first

    second = [*first, _message("assistant", "hello")]
    assert isinstance(store.save(second), Ok)
    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == second
    loaded = store.load()
    assert isinstance(loaded, Ok)
    assert loaded.value == second


def test_history_append_uses_latest_disk_state(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.json")
    store.save([_message("system", "env"), _message("user", "task")])

    result = store.append(_message("assistant", "working"), _message("tool", "out"))

    assert isinstance(result, Ok)
    assert [m["role"] for m in result.value] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    loaded = store.load()
    assert isinstance(loaded, Ok)
    assert loaded.value == result.value


def test_history_external_pruning_is_visible_immediately(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.json")
    store.save(
        [
            _message("system", "env"),
            _message("user", "task"),
            _message("tool", "x" * 5000),
            _message("assistant", "done"),
        ]
    )
    assert isinstance(store.load(), Ok)

    # The model prunes the bulky tool output with Bash; the next load sees it.
    pruned = [_message("system", "env"), _message("user", "task")]
    store.path.write_text(json.dumps(pruned), encoding="utf-8")

    loaded = store.load()
    assert isinstance(loaded, Ok)
    assert loaded.value == pruned


def test_history_corruption_restores_backup_and_reports_error(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.json")
    store.save([_message("system", "env")])
    latest = [_message("system", "env"), _message("user", "hello")]
    store.save(latest)
    store.path.write_text("{not json", encoding="utf-8")

    corrupted = store.load()

    assert isinstance(corrupted, Err)
    assert corrupted.error.code == "history_corrupted"
    assert json.loads(store.path.read_text(encoding="utf-8")) == latest
    recovered = store.load()
    assert isinstance(recovered, Ok)
    assert recovered.value == latest


def test_history_invalid_schema_is_rejected(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.json")

    result = store.save([{"content": "missing role"}])
    assert isinstance(result, Err)
    assert result.error.code == "history_invalid_schema"
    assert not store.path.exists()

    store.path.write_text(json.dumps([_message("user", "ok"), "not a dict"]))
    loaded = store.load()
    assert isinstance(loaded, Err)
    assert loaded.error.code == "history_corrupted"


def test_history_symlink_body_is_rejected_and_target_untouched(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = tmp_path / "target.json"
    original = [_message("user", "original")]
    target.write_text(json.dumps(original), encoding="utf-8")
    workspace.joinpath("history.json").symlink_to(target)
    store = HistoryStore(workspace / "history.json")

    loaded = store.load()
    assert isinstance(loaded, Err)
    assert loaded.error.code == "history_corrupted"
    assert json.loads(target.read_text(encoding="utf-8")) == original

    saved = store.save([_message("user", "new")])
    assert isinstance(saved, Err)
    assert json.loads(target.read_text(encoding="utf-8")) == original


def test_symlink_body_is_replaced_by_backup_not_target(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]
    assert isinstance(store.save(first), Ok)
    latest = [*first, _message("assistant", "hello")]
    assert isinstance(store.save(latest), Ok)

    target = tmp_path / "target.json"
    original = [_message("user", "keep")]
    target.write_text(json.dumps(original), encoding="utf-8")
    store.path.unlink()
    store.path.symlink_to(target)

    result = store.load()
    assert isinstance(result, Err)
    assert result.error.code == "history_corrupted"
    assert not store.path.is_symlink()
    assert json.loads(store.path.read_text(encoding="utf-8")) == latest
    assert json.loads(target.read_text(encoding="utf-8")) == original


def test_history_backup_symlink_is_not_written(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]
    assert isinstance(store.save(first), Ok)

    target = tmp_path / "target.json"
    original = [_message("user", "keep")]
    target.write_text(json.dumps(original), encoding="utf-8")
    store.backup_path.unlink()
    store.backup_path.symlink_to(target)

    saved = store.save([*first, _message("assistant", "hello")])
    assert isinstance(saved, Err)
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert json.loads(store.path.read_text(encoding="utf-8")) == first


def test_corrupt_history_does_not_read_symlinked_backup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    target = tmp_path / "target.json"
    target.write_text(json.dumps([_message("user", "from target")]), encoding="utf-8")
    store.backup_path.parent.mkdir(parents=True, exist_ok=True)
    store.backup_path.symlink_to(target)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{not json", encoding="utf-8")

    result = store.load()

    assert isinstance(result, Err)
    assert result.error.code == "history_corrupted"
    assert store.path.read_text(encoding="utf-8") == "{not json"
    assert json.loads(target.read_text(encoding="utf-8")) == [
        _message("user", "from target")
    ]


def test_missing_history_restores_from_backup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]
    assert isinstance(store.save(first), Ok)
    latest = [*first, _message("assistant", "hello")]
    assert isinstance(store.save(latest), Ok)
    store.path.unlink()

    result = store.load()

    assert isinstance(result, Err)
    assert result.error.code == "history_corrupted"
    assert result.error.message == "history file was missing and restored from backup"
    assert not store.path.is_symlink()
    assert json.loads(store.path.read_text(encoding="utf-8")) == latest
    reloaded = store.load()
    assert isinstance(reloaded, Ok)
    assert reloaded.value == latest


def test_restore_backup_replaces_history_with_latest_sendable_state(
    tmp_path: Path,
) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]
    latest = [*first, _assistant_calls("call-1"), _tool_message("call-1")]
    assert isinstance(store.save(first), Ok)
    assert isinstance(store.save(latest), Ok)
    store.path.write_text(json.dumps([{"role": "tool", "content": "orphan"}]))

    restored = store.restore_backup()

    assert isinstance(restored, Ok)
    assert restored.value == latest
    assert json.loads(store.path.read_text(encoding="utf-8")) == latest


def test_restore_backup_fails_without_a_sendable_backup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    store.backup_path.parent.mkdir(parents=True, exist_ok=True)
    store.backup_path.write_text(
        json.dumps([_assistant_calls("call-1")]), encoding="utf-8"
    )

    restored = store.restore_backup()

    assert isinstance(restored, Err)
    assert restored.error.code == "history_corrupted"
    assert not store.path.exists()


def test_restore_backup_fails_when_missing(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")

    restored = store.restore_backup()

    assert isinstance(restored, Err)
    assert restored.error.code == "history_corrupted"


def test_validate_chat_history_rejects_tool_calls_on_non_assistant() -> None:
    result = validate_chat_history(
        [
            {
                "role": "user",
                "content": "hi",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": "{}"},
                    }
                ],
            }
        ]
    )

    assert isinstance(result, Err)
    assert result.error.code == "history_invalid_pairs"
    assert result.error.message == "non-assistant message cannot contain tool_calls"


def test_validate_chat_history_accepts_complete_pairs() -> None:
    messages = [
        _message("user", "run"),
        _assistant_calls("call-1", "call-2"),
        _tool_message("call-2"),
        _tool_message("call-1"),
        _message("assistant", "done"),
    ]

    assert isinstance(validate_chat_history(messages), Ok)


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([_tool_message("call-1")], id="orphan-tool"),
        pytest.param(
            [_message("user", "hi"), _tool_message("call-1")],
            id="orphan-after-user",
        ),
        pytest.param(
            [_assistant_calls("call-1", "call-2"), _tool_message("call-1")],
            id="missing-result",
        ),
        pytest.param(
            [
                _assistant_calls("call-1"),
                _tool_message("call-1"),
                _tool_message("call-1"),
            ],
            id="duplicate-result",
        ),
        pytest.param(
            [_assistant_calls("call-1"), _tool_message("call-2")],
            id="wrong-result",
        ),
        pytest.param(
            [
                _assistant_calls("call-1"),
                _tool_message("call-1"),
                _message("user", "hi"),
                _tool_message("call-1"),
            ],
            id="tool-after-user",
        ),
        pytest.param(
            [{"role": "assistant", "tool_calls": "nope"}],
            id="non-list-calls",
        ),
        pytest.param(
            [{"role": "assistant", "tool_calls": [{"type": "function"}]}],
            id="missing-call-id",
        ),
        pytest.param(
            [{"role": "assistant", "tool_calls": [{"id": "", "type": "function"}]}],
            id="empty-call-id",
        ),
        pytest.param(
            [_message("wizard", "unknown role")],
            id="unknown-role",
        ),
        pytest.param(
            [{"role": "assistant", "tool_calls": [{"id": "call-1"}]}],
            id="missing-call-type",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": None}
                    ],
                }
            ],
            id="missing-function",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "execute_bash"},
                        }
                    ],
                }
            ],
            id="missing-arguments",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "execute_bash",
                                "arguments": {"command": "ls"},
                            },
                        }
                    ],
                }
            ],
            id="non-string-arguments",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "call",
                            "function": {
                                "name": "execute_bash",
                                "arguments": "{}",
                            },
                        }
                    ],
                }
            ],
            id="wrong-call-type",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "", "arguments": "{}"},
                        }
                    ],
                }
            ],
            id="empty-function-name",
        ),
        pytest.param(
            [_assistant_calls("call-1"), {"role": "tool", "content": "x"}],
            id="missing-tool-call-id",
        ),
        pytest.param([{"content": "missing role"}], id="missing-role"),
        pytest.param(["not a dict"], id="non-dict"),
    ],
)
def test_validate_chat_history_rejects_broken_pairs(
    messages: list[Any],
) -> None:
    assert isinstance(validate_chat_history(messages), Err)


def test_save_inconsistent_pair_does_not_overwrite_backup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    first = [_message("system", "env"), _message("user", "hi")]
    second = [*first, _message("assistant", "hello")]
    assert isinstance(store.save(first), Ok)
    assert isinstance(store.save(second), Ok)
    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == second

    broken = [
        *second,
        _assistant_calls("call-1"),
        _message("assistant", "still no tool result"),
    ]
    assert isinstance(store.save(broken), Ok)

    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == second
    loaded = store.load()
    assert isinstance(loaded, Ok)
    assert loaded.value == broken


def test_unsendable_role_or_tool_calls_does_not_overwrite_backup(
    tmp_path: Path,
) -> None:
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    valid = [_message("system", "env"), _message("user", "hi")]
    assert isinstance(store.save(valid), Ok)
    unknown_role = [*valid, _message("wizard", "unknown")]
    broken_call = [
        *valid,
        {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function"}]},
    ]

    assert isinstance(validate_chat_history(unknown_role), Err)
    assert isinstance(validate_chat_history(broken_call), Err)
    assert isinstance(store.save(unknown_role), Ok)
    assert isinstance(store.save(broken_call), Ok)

    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == valid


def test_execute_bash_is_the_only_tool() -> None:
    specs = get_tool_specs()

    assert len(specs) == 1
    assert specs[0] is EXECUTE_BASH_TOOL_SPEC
    function = specs[0]["function"]
    assert function["name"] == "execute_bash"
    parameters = function["parameters"]
    assert parameters["type"] == "object"
    assert set(parameters["properties"]) == {"command", "timeout_sec"}
    assert parameters["required"] == ["command", "timeout_sec"]
    assert parameters["additionalProperties"] is False
    assert "default" not in parameters["properties"]["timeout_sec"]


@pytest.mark.anyio
async def test_dispatch_unknown_tool_is_rejected() -> None:
    runner = FakeRunner()

    result = await dispatch_tool_call(
        ToolCall(id="1", name="read_file", arguments={"command": "ls"}), runner
    )

    assert isinstance(result, Err)
    assert result.error.code == "unknown_tool"
    assert runner.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {"command": "", "timeout_sec": 5},
        {"command": "   ", "timeout_sec": 5},
        {"command": "ls"},
        {"command": "ls", "timeout_sec": True},
        {"command": "ls", "timeout_sec": 0},
        {"command": "ls", "timeout_sec": -1},
        {"command": "ls", "timeout_sec": "5"},
        {"command": 5, "timeout_sec": 5},
    ],
)
async def test_dispatch_invalid_arguments_are_rejected(
    arguments: dict[str, Any],
) -> None:
    runner = FakeRunner()

    result = await dispatch_tool_call(
        ToolCall(id="1", name="execute_bash", arguments=arguments), runner
    )

    assert isinstance(result, Err)
    assert result.error.code == "invalid_tool_args"
    assert runner.calls == []


@pytest.mark.anyio
async def test_dispatch_valid_call_delegates_to_runner() -> None:
    runner = FakeRunner()

    result = await dispatch_tool_call(
        ToolCall(
            id="1",
            name="execute_bash",
            arguments={"command": "ls -la", "timeout_sec": 30},
        ),
        runner,
    )

    assert isinstance(result, Ok)
    assert result.value == "ls -la:30"
    assert runner.calls == [("ls -la", 30)]
