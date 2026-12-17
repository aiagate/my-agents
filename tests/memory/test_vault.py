"""Tests for the plain Markdown vault, prompt notes, L0 logging and git snapshots."""

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from my_agents.memory import MEMORY_INDEX_NAME, Vault


@pytest.fixture
def vault(tmp_vault: Path) -> Vault:
    instance = Vault(tmp_vault)
    instance.ensure_initialized()
    return instance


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
    assert "## [03:04:05] User\n\nこんにちは" in text
    assert "## [03:04:05] Event (agent_event)\n\n添付付き\n[attachment: image]" in text
    assert "AAAAAAAA" not in text
    assert "## [03:04:05] Assistant" in text
    assert "- [tool_call] execute_bash(" in text
    assert "TOOL_OUTPUT_SHOULD_NOT_APPEAR" not in text
    assert "## [03:04:05] Assistant\n\n了解しました" in text
    tool_line = next(line for line in text.splitlines() if "[tool_call]" in line)
    assert len(tool_line) <= len("- [tool_call] execute_bash()") + 200
    assert "x" * 201 not in tool_line

    vault.append_raw_conversation([{"role": "user", "content": "二回目"}], when=when)
    appended = path.read_text(encoding="utf-8")
    assert appended.startswith(text)
    assert appended.count("こんにちは") == 1
    assert "二回目" in appended


def test_append_raw_conversation_ignores_tool_only_entries(vault: Vault) -> None:
    path = vault.append_raw_conversation(
        [{"role": "tool", "tool_call_id": "c", "content": "huge"}],
        when=datetime(2025, 1, 2, 3, 4, 5),
    )

    assert path is None
    assert not (vault.root / "raw").exists()


def test_git_snapshot_without_repository_returns_false(vault: Vault) -> None:
    assert vault.git_snapshot("chore(memory): no repo") is False


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_git_snapshot_commits_changes_with_fallback_identity(vault: Vault) -> None:
    subprocess.run(["git", "init"], cwd=vault.root, check=True, capture_output=True)
    vault.write_note("raw/note.md", "one\n")

    assert vault.git_snapshot("first snapshot") is True
    assert vault.git_snapshot("no changes") is False

    subject = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=vault.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert subject == "first snapshot"
    vault.write_note("raw/note.md", "two\n")
    assert vault.git_snapshot("second snapshot") is True
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=vault.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""
