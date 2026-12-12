"""Tests for the plain Markdown vault."""

from pathlib import Path

import pytest

from my_agents.memory import MEMORY_INDEX_NAME, Vault


@pytest.fixture
def vault(tmp_vault: Path) -> Vault:
    return Vault(tmp_vault)


def test_ensure_initialized_creates_root(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "vault"

    assert Vault(root).ensure_initialized() == root
    assert root.is_dir()


def test_memory_index_roundtrip(vault: Vault, tmp_vault: Path) -> None:
    assert vault.read_memory_index() == ""

    path = vault.write_memory_index("# Memory\n\n- item\n")

    assert path == tmp_vault / MEMORY_INDEX_NAME
    assert path.read_text(encoding="utf-8") == "# Memory\n\n- item\n"
    assert vault.read_memory_index() == "# Memory\n\n- item\n"


def test_read_missing_note_raises(vault: Vault) -> None:
    with pytest.raises(FileNotFoundError):
        vault.read_note("missing.md")


def test_write_note_overwrites_creates_dirs_and_allows_long_japanese(
    vault: Vault, tmp_vault: Path
) -> None:
    path = vault.write_note("notes/深い/メモ.md", "first\n")

    assert path == tmp_vault / "notes" / "深い" / "メモ.md"
    assert path.is_file()

    long_body = "\n".join(f"line {index}" for index in range(80))
    vault.write_note("notes/深い/メモ.md", long_body)
    assert vault.read_note("notes/深い/メモ.md") == long_body
    assert len(vault.read_note("notes/深い/メモ.md").splitlines()) == 80


def test_delete_note(vault: Vault) -> None:
    vault.write_note("a.md", "x")

    vault.delete_note("a.md")
    vault.delete_note("a.md")

    assert vault.list_notes() == []
    with pytest.raises(FileNotFoundError):
        vault.read_note("a.md")


def test_list_notes_includes_subdirectories_and_handles_missing(vault: Vault) -> None:
    assert vault.list_notes() == []

    vault.write_note("b.md", "b")
    vault.write_note("sub/a.md", "a")
    vault.write_note("sub/deeper/c.md", "c")
    vault.write_note("sub/ignore.txt", "text")

    assert [path.as_posix() for path in vault.list_notes()] == ["b.md", "sub/a.md", "sub/deeper/c.md"]
    assert [path.as_posix() for path in vault.list_notes("sub")] == ["sub/a.md", "sub/deeper/c.md"]
    assert vault.list_notes("missing") == []


def test_symlinked_notes_are_readable_and_writable(vault: Vault, tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    (external / "existing.md").write_text("linked\n", encoding="utf-8")
    (vault.root / "link").symlink_to(external, target_is_directory=True)

    assert vault.read_note("link/existing.md") == "linked\n"

    path = vault.write_note("link/new.md", "through symlink\n")
    assert (external / "new.md").read_text(encoding="utf-8") == "through symlink\n"
    assert path == vault.root / "link" / "new.md"
