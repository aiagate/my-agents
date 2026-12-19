"""Tests for the plain Markdown vault, prompt notes, L0 logging and git snapshots."""

import json
import shutil
import subprocess
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from my_agents.memory import MEMORY_INDEX_NAME, Vault


@pytest.fixture
def vault(tmp_vault: Path) -> Vault:
    instance = Vault(tmp_vault)
    instance.ensure_initialized()
    return instance


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    assert text.startswith("---\n")
    header, body = text.split("\n---\n", 1)
    metadata = yaml.safe_load(header[4:])
    assert isinstance(metadata, dict)
    return metadata, body.lstrip("\n")


def _yaml_text(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def test_ensure_initialized_creates_only_root(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "vault"

    assert Vault(root).ensure_initialized() == root
    assert root.is_dir()
    assert list(root.iterdir()) == []


def test_prompt_notes_combine_shared_and_profile_files(tmp_vault: Path) -> None:
    vault = Vault(tmp_vault, profile_dir="agents/custom")
    profile = tmp_vault / "agents" / "custom"
    profile.mkdir(parents=True)
    (tmp_vault / "USER.md").write_text("shared user", encoding="utf-8")
    (tmp_vault / "MEMORY.md").write_text("shared memory", encoding="utf-8")
    (profile / "SOUL.md").write_text("profile soul", encoding="utf-8")
    (profile / "IDENTITY.md").write_text("profile identity", encoding="utf-8")
    (profile / "AGENTS.md").write_text("profile agents", encoding="utf-8")
    (profile / "TOOLS.md").write_text("profile tools", encoding="utf-8")
    (profile / "PROACTIVE_PREFERENCES.md").write_text("profile proactive", encoding="utf-8")

    assert vault.read_prompt_notes(foreground=True) == {
        "SOUL.md": "profile soul",
        "IDENTITY.md": "profile identity",
        "AGENTS.md": "profile agents",
        "TOOLS.md": "profile tools",
        "USER.md": "shared user",
        "MEMORY.md": "shared memory",
        "PROACTIVE_PREFERENCES.md": "profile proactive",
    }
    assert vault.read_prompt_notes(foreground=False) == {
        "AGENTS.md": "profile agents",
        "TOOLS.md": "profile tools",
        "USER.md": "shared user",
        "MEMORY.md": "shared memory",
    }


def test_blank_profile_dir_uses_vault_root_and_skips_missing_or_empty(tmp_vault: Path) -> None:
    vault = Vault(tmp_vault, profile_dir="  ")
    (tmp_vault / "SOUL.md").write_text("root soul", encoding="utf-8")
    (tmp_vault / "USER.md").write_text(" \n", encoding="utf-8")
    (tmp_vault / "AGENTS.md").write_text("root agents", encoding="utf-8")

    assert vault.read_prompt_notes(foreground=True) == {"SOUL.md": "root soul", "AGENTS.md": "root agents"}
    assert vault.read_prompt_notes(foreground=False) == {"AGENTS.md": "root agents"}


def test_prompt_notes_reject_symlinks(vault: Vault, tmp_path: Path) -> None:
    target = tmp_path / "target.md"
    target.write_text("external", encoding="utf-8")
    (vault.root / "USER.md").symlink_to(target)

    with pytest.raises(ValueError, match="symbolic links"):
        vault.read_prompt_notes(foreground=True)


def test_generic_note_io_is_atomic_and_unrestricted(vault: Vault, tmp_vault: Path) -> None:
    path = vault.write_note("memory/l1/深い/メモ.md", "first\n")

    assert path == tmp_vault / "memory" / "l1" / "深い" / "メモ.md"
    body = "\n".join(f"line {index} 長い行" for index in range(2000))
    vault.write_note("memory/l1/深い/メモ.md", body)
    assert vault.read_note("memory/l1/深い/メモ.md") == body
    assert [p.name for p in tmp_vault.rglob(".tmp-*")] == []
    with pytest.raises(ValueError):
        vault.write_note(".", "root")
    with pytest.raises(FileNotFoundError):
        vault.read_note("missing.md")


def test_list_files_filters_suffixes_and_skips_symlinks(vault: Vault, tmp_path: Path) -> None:
    vault.write_note("raw/b.md", "b")
    vault.write_note("raw/sub/a.txt", "a")
    vault.write_note("raw/sub/c.csv", "x,y")
    external = tmp_path / "external"
    external.mkdir()
    (external / "hidden.md").write_text("hidden", encoding="utf-8")
    (vault.root / "raw" / "link").symlink_to(external, target_is_directory=True)

    assert [path.as_posix() for path in vault.list_files("raw")] == ["raw/b.md"]
    assert [path.as_posix() for path in vault.list_files("raw", suffixes=(".md", ".txt", ".csv"))] == [
        "raw/b.md",
        "raw/sub/a.txt",
        "raw/sub/c.csv",
    ]
    assert vault.list_files("missing") == []


def test_list_files_skips_dot_files_and_turn_id_ignores_stale_staging_files(vault: Vault) -> None:
    conversations = vault.root / "raw" / "conversations"
    conversations.mkdir(parents=True)
    (conversations / ".tmp-stale.md").write_text(
        "<!-- turn:turn-1 at:2025-01-02T03:04:05+00:00 -->\nstale",
        encoding="utf-8",
    )
    (conversations / ".hidden.md").write_text("hidden", encoding="utf-8")
    vault.write_note("raw/.hidden.txt", "hidden")
    vault.write_note("raw/visible.md", "visible")

    assert [path.as_posix() for path in vault.list_files("raw", suffixes=(".md", ".txt"))] == ["raw/visible.md"]
    assert [path.as_posix() for path in vault.list_files("raw/conversations")] == []

    path = vault.append_raw_conversation(
        [{"role": "user", "content": "こんにちは"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
        turn_id="turn-1",
    )

    assert path == conversations / "2025-01-02.md"
    assert "こんにちは" in path.read_text(encoding="utf-8")


def test_stage_uses_tmp_suffix(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    suffixes: list[str | None] = []
    real_mkstemp = tempfile.mkstemp

    def spy(*args: Any, **kwargs: Any) -> tuple[int, str]:
        suffixes.append(kwargs.get("suffix"))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr("my_agents.memory.vault.tempfile.mkstemp", spy)

    vault.write_note("raw/note.md", "content")

    assert suffixes == [".tmp"]


def test_path_traversal_absolute_and_symlinks_are_rejected(vault: Vault, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("secret\n", encoding="utf-8")

    for rel_path in ("../outside.md", "memory/../../outside.md", str(outside)):
        with pytest.raises(ValueError):
            vault.write_note(rel_path, "nope")
        with pytest.raises(ValueError):
            vault.read_note(rel_path)

    link = vault.root / "memory" / "link.md"
    link.parent.mkdir()
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic links"):
        vault.write_note("memory/link.md", "through link")
    with pytest.raises(ValueError, match="symbolic links"):
        vault.read_note("memory/link.md")
    assert outside.read_text(encoding="utf-8") == "secret\n"

    external = tmp_path / "external"
    external.mkdir()
    (vault.root / "memory" / "dir-link").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        vault.write_note("memory/dir-link/new.md", "nope")
    assert not (external / "new.md").exists()


def test_memory_index_roundtrip(vault: Vault, tmp_vault: Path) -> None:
    assert vault.read_memory_index() == ""

    path = vault.write_memory_index("# Memory\n\n- item\n")

    assert path == tmp_vault / MEMORY_INDEX_NAME
    assert vault.read_memory_index() == "# Memory\n\n- item\n"


def test_delete_note_removes_regular_file(vault: Vault) -> None:
    vault.write_note("notes/gone.md", "x")

    vault.delete_note("notes/gone.md")

    assert vault.list_files("notes") == []


def test_delete_note_missing_is_noop_and_rejects_symlink(vault: Vault, tmp_path: Path) -> None:
    vault.delete_note("notes/missing.md")
    target = tmp_path / "outside.md"
    target.write_text("outside\n", encoding="utf-8")
    link = vault.root / "notes" / "link.md"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symbolic links"):
        vault.delete_note("notes/link.md")

    assert target.read_text(encoding="utf-8") == "outside\n"


def test_append_raw_conversation_filters_noise_and_is_deterministic(vault: Vault) -> None:
    long_args = json.dumps({"command": "echo " + ("x" * 300)}, ensure_ascii=False)
    when = datetime(2025, 1, 2, 3, 4, 5)
    entries = [
        {"role": "user", "content": "こんにちは"},
        {
            "role": "user",
            "name": "agent_event",
            "content": [
                {"type": "text", "text": "添付付き"},
                {"type": "image", "source": {"type": "data", "value": "A" * 500}},
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "execute_bash", "arguments": long_args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "TOOL_OUTPUT_SHOULD_NOT_APPEAR"},
        {"role": "assistant", "content": "了解しました"},
    ]

    path = vault.append_raw_conversation(entries, when=when)

    assert path == vault.root / "raw" / "conversations" / "2025-01-02.md"
    text = path.read_text(encoding="utf-8")
    metadata, body = _parse_frontmatter(text)
    assert metadata["type"] == "conversation_log"
    assert _yaml_text(metadata["date"]) == "2025-01-02"
    assert metadata["generated"]["by"] == "my-agents:l0"
    assert _yaml_text(metadata["generated"]["at"]).startswith("2025-01-02T03:04:05")
    assert datetime.fromisoformat(_yaml_text(metadata["generated"]["at"])).tzinfo is not None
    assert "<!-- at:2025-01-02T03:04:05" in body
    assert "## User\n\nこんにちは" in body
    assert "## Event (agent_event)\n\n添付付き\n[attachment: image]" in body
    assert "AAAAAAAA" not in text
    assert "## Assistant" in body
    assert "- [tool_call] execute_bash(" in body
    assert "TOOL_OUTPUT_SHOULD_NOT_APPEAR" not in text
    assert "## Assistant\n\n了解しました" in body
    assert "[03:04:05]" not in text
    tool_line = next(line for line in body.splitlines() if "[tool_call]" in line)
    assert len(tool_line) <= len("- [tool_call] execute_bash()") + 200
    assert "x" * 201 not in tool_line

    later = datetime(2025, 1, 2, 4, 5, 6)
    vault.append_raw_conversation([{"role": "user", "content": "二回目"}], when=later)
    appended = path.read_text(encoding="utf-8")
    updated, appended_body = _parse_frontmatter(appended)
    assert _yaml_text(updated["generated"]["at"]).startswith("2025-01-02T04:05:06")
    assert appended_body.startswith(body)
    assert appended.count("こんにちは") == 1
    assert "二回目" in appended_body
    assert "<!-- at:2025-01-02T04:05:06" in appended_body


def test_append_raw_conversation_ignores_tool_only_entries(vault: Vault) -> None:
    path = vault.append_raw_conversation(
        [{"role": "tool", "tool_call_id": "c", "content": "huge"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
    )

    assert path is None
    assert not (vault.root / "raw").exists()


def test_append_raw_conversation_turn_id_is_idempotent_across_days(vault: Vault) -> None:
    entries = [{"role": "user", "content": "こんにちは"}, {"role": "assistant", "content": "了解"}]
    day1 = datetime(2025, 1, 2, 3, 4, 5)

    path = vault.append_raw_conversation(entries, when=day1, turn_id="turn-1")

    assert path == vault.root / "raw" / "conversations" / "2025-01-02.md"
    text = path.read_text(encoding="utf-8")
    assert "<!-- turn:turn-1 at:2025-01-02T03:04:05" in text
    assert text.index("<!-- turn:turn-1 at:") < text.index("こんにちは")
    assert vault.append_raw_conversation(entries, when=day1, turn_id="turn-1") is None
    assert path.read_text(encoding="utf-8") == text

    day2 = datetime(2025, 1, 3, 4, 0, 0)
    assert vault.append_raw_conversation(entries, when=day2, turn_id="turn-1") is None
    assert not (vault.root / "raw" / "conversations" / "2025-01-03.md").exists()

    day4 = datetime(2025, 1, 5, 4, 0, 0)
    assert vault.append_raw_conversation(entries, when=day4, turn_id="turn-1") is None
    assert not (vault.root / "raw" / "conversations" / "2025-01-05.md").exists()

    next_path = vault.append_raw_conversation([{"role": "user", "content": "二回目"}], when=day2, turn_id="turn-2")
    assert next_path == vault.root / "raw" / "conversations" / "2025-01-03.md"
    assert "<!-- turn:turn-2 at:2025-01-03T04:00:00" in next_path.read_text(encoding="utf-8")


def test_append_raw_conversation_adds_frontmatter_to_handwritten_file_and_uses_entry_timestamp(
    vault: Vault,
) -> None:
    path = vault.root / "raw" / "conversations" / "2025-01-02.md"
    path.parent.mkdir(parents=True)
    path.write_text("# handwritten\n", encoding="utf-8")

    vault.append_raw_conversation(
        [{"role": "user", "content": "hi", "timestamp": "2025-01-02T01:02:03+00:00"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
        turn_id="turn-1",
    )

    metadata, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
    assert metadata["type"] == "conversation_log"
    assert _yaml_text(metadata["date"]) == "2025-01-02"
    assert metadata["generated"]["by"] == "my-agents:l0"
    assert body.startswith("# handwritten\n")
    assert "<!-- turn:turn-1 at:2025-01-02T01:02:03+00:00 -->" in body
    assert "## User\n\nhi" in body


def test_git_snapshot_without_snapshot_dir_returns_false(vault: Vault) -> None:
    assert vault.git_snapshot("chore(memory): no repo") is False
    assert not (vault.root / ".git").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_git_snapshot_uses_isolated_git_dir_and_rejects_encoding_errors(tmp_vault: Path, tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "state" / "vault_snapshots.git"
    vault = Vault(tmp_vault, snapshot_git_dir=snapshot_dir)
    vault.ensure_initialized()
    malicious = tmp_vault / ".git"
    (malicious / "hooks").mkdir(parents=True)
    marker = tmp_path / "hook-ran"
    hook = malicious / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    hook.chmod(0o755)
    vault.write_note("raw/note.md", "one\n")
    (tmp_vault / "raw" / "binary.dat").write_bytes(b"\xff\xfe\x00\x80")

    assert vault.git_snapshot("first snapshot") is True
    assert vault.git_snapshot("no changes") is False
    assert not marker.exists()
    assert not (tmp_vault / ".git" / "config").exists()

    subject = subprocess.run(
        ["git", f"--git-dir={snapshot_dir}", "log", "-1", "--pretty=%s"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert subject == "first snapshot"
    vault.write_note("raw/note.md", "two\n")
    assert vault.git_snapshot("second snapshot") is True
    status = subprocess.run(
        ["git", f"--git-dir={snapshot_dir}", f"--work-tree={tmp_vault}", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_git_snapshot_hardens_config_and_avoids_text_decode(
    tmp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = tmp_path / "snapshots.git"
    vault = Vault(tmp_vault, snapshot_git_dir=snapshot_dir)
    vault.ensure_initialized()
    vault.write_note("raw/note.md", "one\n")
    calls: list[tuple[list[str], dict]] = []
    real_run = subprocess.run

    def spy(args, **kwargs):
        calls.append((list(args), kwargs))
        return real_run(args, **kwargs)

    monkeypatch.setattr("my_agents.memory.vault.subprocess.run", spy)

    assert vault.git_snapshot("snapshot") is True
    assert len(calls) >= 4
    for argv, kwargs in calls:
        assert argv[:2] == ["git", "-c"]
        assert "core.hooksPath=/dev/null" in argv
        assert "core.fsmonitor=false" in argv
        assert "user.name=my-agents" in argv
        assert "user.email=my-agents@local" in argv
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        assert "text" not in kwargs
        assert kwargs["env"]["GIT_CONFIG_NOSYSTEM"] == "1"
        assert kwargs["env"]["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert any(f"--git-dir={snapshot_dir}" in argv for argv, _ in calls)
    assert any(f"--work-tree={tmp_vault}" in argv for argv, _ in calls)


def test_git_snapshot_handles_os_error_and_subprocess_error(
    tmp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = Vault(tmp_vault, snapshot_git_dir=tmp_path / "snapshots.git")
    vault.ensure_initialized()
    vault.write_note("raw/note.md", "one\n")

    def fail(*args, **kwargs):
        raise OSError("git missing")

    monkeypatch.setattr("my_agents.memory.vault.subprocess.run", fail)

    assert vault.git_snapshot("snapshot") is False


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_git_snapshot_resolves_relative_snapshot_dir_before_use(
    tmp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    vault = Vault(tmp_vault, snapshot_git_dir=Path("state/vault_snapshots.git"))
    vault.ensure_initialized()
    vault.write_note("raw/note.md", "one\n")

    assert vault._snapshot_git_dir is not None and vault._snapshot_git_dir.is_absolute()
    assert vault.git_snapshot("relative snapshot") is True
    assert (tmp_path / "state" / "vault_snapshots.git" / "HEAD").exists()
    assert not (tmp_vault / ".git").exists()
    subject = subprocess.run(
        ["git", f"--git-dir={tmp_path / 'state' / 'vault_snapshots.git'}", "log", "-1", "--pretty=%s"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert subject == "relative snapshot"


@pytest.mark.parametrize("nested", [True, False])
def test_git_snapshot_rejects_snapshot_dir_overlapping_vault(tmp_vault: Path, tmp_path: Path, nested: bool) -> None:
    snapshot_dir = tmp_vault / "state" / "vault_snapshots.git" if nested else tmp_path
    vault = Vault(tmp_vault, snapshot_git_dir=snapshot_dir)
    vault.ensure_initialized()
    vault.write_note("raw/note.md", "one\n")

    assert vault.git_snapshot("overlap") is False
    assert not (tmp_vault / ".git").exists()
    if nested:
        assert not snapshot_dir.exists()
    assert vault._git(snapshot_dir, ["init", "--bare", str(snapshot_dir)], work_tree=False, cwd=tmp_path) is False
    assert not (tmp_vault / ".git").exists()
    if nested:
        assert not snapshot_dir.exists()


def test_append_raw_conversation_preserves_yaml_types_and_values(vault: Vault) -> None:
    path = vault.root / "raw" / "conversations" / "2025-01-02.md"
    path.parent.mkdir(parents=True)
    initial = "---\n" + yaml.safe_dump(
        {
            "type": "conversation_log",
            "date": "2025-01-02",
            "tags": [],
            "code": "001",
            "note": "a: b\r\nline",
        },
        sort_keys=False,
        allow_unicode=True,
    )
    path.write_text(initial + "---\n# existing\n", encoding="utf-8")

    vault.append_raw_conversation(
        [{"role": "user", "content": "hi"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
    )

    metadata, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
    assert metadata["tags"] == []
    assert metadata["code"] == "001"
    assert metadata["note"] == "a: b\r\nline"
    assert metadata["generated"]["by"] == "my-agents:l0"
    assert body.startswith("# existing\n")
    assert "## User\n\nhi" in body


def test_append_raw_conversation_treats_invalid_date_frontmatter_as_body(vault: Vault) -> None:
    path = vault.root / "raw" / "conversations" / "2025-01-02.md"
    path.parent.mkdir(parents=True)
    original = "---\ntype: conversation_log\ndate: 2026-02-30\n---\n# existing\n"
    path.write_text(original, encoding="utf-8")

    vault.append_raw_conversation(
        [{"role": "user", "content": "hi"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
    )

    text = path.read_text(encoding="utf-8")
    metadata, body = _parse_frontmatter(text)
    assert metadata["type"] == "conversation_log"
    assert _yaml_text(metadata["date"]) == "2025-01-02"
    assert original in body
    assert "## User\n\nhi" in body


def test_append_raw_conversation_treats_non_mapping_frontmatter_as_body(vault: Vault) -> None:
    path = vault.root / "raw" / "conversations" / "2025-01-02.md"
    path.parent.mkdir(parents=True)
    original = "---\n# 決定\n申請済み\n---\n# existing\n"
    path.write_text(original, encoding="utf-8")

    vault.append_raw_conversation(
        [{"role": "user", "content": "hi"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
    )

    metadata, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
    assert metadata["type"] == "conversation_log"
    assert original in body
    assert "## User\n\nhi" in body


def test_append_raw_conversation_ignores_incomplete_turn_comment(vault: Vault) -> None:
    path = vault.root / "raw" / "conversations" / "2025-01-02.md"
    path.parent.mkdir(parents=True)
    path.write_text("<!-- turn:turn-1 example\nold\n", encoding="utf-8")

    result = vault.append_raw_conversation(
        [{"role": "user", "content": "hi"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
        turn_id="turn-1",
    )

    assert result == path
    text = path.read_text(encoding="utf-8")
    assert "## User\n\nhi" in text
    assert text.count("<!-- turn:turn-1 at:") == 1
