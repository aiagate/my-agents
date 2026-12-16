from pathlib import Path

import pytest

from my_agents.agents.conversation.history import (
    HistoryError,
    HistoryStore,
    model_history,
)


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

    store.save([])
    assert store.load() == []
    assert store.path.exists()


@pytest.mark.parametrize(
    "invalid",
    [
        {"role": "tool", "tool_call_id": "missing", "content": "unmatched"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
        },
        {"role": "user", "content": [{"type": "image", "source": {"type": "url", "value": "https://example.org/img"}}]},
    ],
)
def test_unusable_history_keeps_last_sendable_backup(tmp_path: Path, invalid: dict) -> None:
    store = HistoryStore(tmp_path / "ws" / "history.json")
    store.append({"role": "user", "content": "saved"})
    original = store.backup_path.read_bytes()
    store.append(invalid)
    with pytest.raises(HistoryError):
        model_history(store.load())
    assert store.backup_path.read_bytes() == original
