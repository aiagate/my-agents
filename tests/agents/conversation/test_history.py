from pathlib import Path

import pytest

from my_agents.agents.conversation.history import (
    HistoryError,
    HistoryStore,
    model_history,
)


def test_sibling_workspaces_keep_separate_history_backups(tmp_path: Path) -> None:
    first = HistoryStore(tmp_path / "first" / "context.json")
    second = HistoryStore(tmp_path / "second" / "context.json")
    first.save([{"role": "user", "content": "first"}])
    assert second.load() == []
    assert first.backup_path != second.backup_path
    assert first.backup_path.parent == tmp_path


def test_history_store_lifecycle(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "nested" / "context.json")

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
    store = HistoryStore(tmp_path / "ws" / "context.json")
    store.append({"role": "user", "content": "saved"})
    original = store.backup_path.read_bytes()
    store.append(invalid)
    with pytest.raises(HistoryError):
        model_history(store.load())
    assert store.backup_path.read_bytes() == original


def test_model_history_prefixes_timestamp_for_user_messages_without_mutating_input() -> None:
    timestamp = "2025-01-02T03:04:05+09:00"
    messages = [
        {"role": "user", "content": "hello", "timestamp": timestamp},
        {"role": "assistant", "content": "hi"},
    ]

    loaded = model_history(messages)

    assert loaded[0].parts[0].content == f"[{timestamp}]\nhello"
    assert messages[0] == {"role": "user", "content": "hello", "timestamp": timestamp}

    already_prefixed = [{"role": "user", "content": f"[{timestamp}]\nhello", "timestamp": timestamp}]
    assert model_history(already_prefixed)[0].parts[0].content == f"[{timestamp}]\nhello"


def test_model_history_prefixes_list_content_and_ignores_invalid_timestamp() -> None:
    timestamp = "2025-01-02T03:04:05+09:00"
    content = [
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "data", "mimeType": "image/png", "value": "AA=="}},
    ]
    messages = [{"role": "user", "content": content, "timestamp": timestamp}]

    loaded = model_history(messages)

    assert loaded[0].parts[0].content[0] == f"[{timestamp}]"
    assert messages[0]["content"] == content

    without_timestamp = model_history([{"role": "user", "content": "plain"}])
    assert without_timestamp[0].parts[0].content == "plain"
    invalid = model_history([{"role": "user", "content": "plain", "timestamp": 123}])
    assert invalid[0].parts[0].content == "plain"


@pytest.mark.parametrize(
    "leading_text",
    ["[{timestamp}]", "[{timestamp}]\nhello"],
)
def test_model_history_does_not_double_prefix_list_content(leading_text: str) -> None:
    timestamp = "2025-01-02T03:04:05+09:00"
    first_text = leading_text.format(timestamp=timestamp)
    content = [
        {"type": "text", "text": first_text},
        {"type": "image", "source": {"type": "data", "mimeType": "image/png", "value": "AA=="}},
    ]
    messages = [{"role": "user", "content": content, "timestamp": timestamp}]

    loaded = model_history(messages)

    parts = loaded[0].parts[0].content
    assert parts[0] == first_text
    assert len(parts) == 2
