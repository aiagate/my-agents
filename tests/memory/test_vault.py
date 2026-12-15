"""Tests for the plain Markdown vault and its write boundaries."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.main import create_app
from my_agents.memory import MEMORY_INDEX_NAME, Vault, VaultRole


@pytest.fixture
def session(tmp_vault: Path) -> Vault:
    vault = Vault(tmp_vault)
    vault.ensure_initialized()
    return vault


@pytest.fixture
def consolidation(tmp_vault: Path) -> Vault:
    vault = Vault(tmp_vault, VaultRole.CONSOLIDATION)
    vault.ensure_initialized()
    return vault


def test_ensure_initialized_creates_layout(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "vault"

    assert Vault(root).ensure_initialized() == root
    for name in (
        "00_inbox",
        "01_handoffs",
        "10_memory/rules",
        "10_memory/daily",
        "10_memory/people",
        "10_memory/groups",
        "99_archive",
    ):
        assert (root / name).is_dir()


def test_startup_adds_only_missing_templates(tmp_path: Path, tmp_vault: Path) -> None:
    settings = Settings(
        obsidian_vault_path=tmp_vault,
        db_path=tmp_path / "test.db",
        workspace_path=tmp_path / "workspace",
    )
    vault = Vault(tmp_vault)
    with TestClient(create_app(settings, enable_scheduler=False)):
        assert {p.name for p in vault.list_notes()} == {
            "SOUL.md",
            "IDENTITY.md",
            "AGENTS.md",
            "USER.md",
            "TOOLS.md",
            "PROACTIVE_PREFERENCES.md",
        }
        assert vault.read_prompt_notes(foreground=True, proactive=True) == {}
        assert vault.read_prompt_notes(foreground=False) == {}

    existing = {path: f"custom {path}\n" for path in [*vault.list_notes(), Path(MEMORY_INDEX_NAME)]}
    for path, content in existing.items():
        (tmp_vault / path).write_text(content, encoding="utf-8")
    vault.ensure_initialized(create_prompt_notes=True)
    assert {path: vault.read_note(path) for path in existing} == existing


def test_prompt_notes_are_selected_before_reading(session: Vault) -> None:
    foreground = {"SOUL.md", "IDENTITY.md", "USER.md", "MEMORY.md", "AGENTS.md"}
    for name in foreground | {"TOOLS.md", "PROACTIVE_PREFERENCES.md"}:
        (session.root / name).write_text(f"content of {name}", encoding="utf-8")
        if name == "USER.md":
            session.write_note(name, "updated")
            assert session.read_note(name) == "updated"
        else:
            with pytest.raises(PermissionError):
                session.write_note(name, "override")
        with pytest.raises(PermissionError):
            session.delete_note(name)

    assert set(session.read_prompt_notes(foreground=True)) == foreground
    assert set(session.read_prompt_notes(foreground=True, proactive=True)) == foreground | {"PROACTIVE_PREFERENCES.md"}
    assert set(session.read_prompt_notes(foreground=False, proactive=True)) == {"AGENTS.md", "TOOLS.md"}

    (session.root / "AGENTS.md").unlink()
    (session.root / "TOOLS.md").write_text(" \n", encoding="utf-8")
    (session.root / "SOUL.md").unlink()
    (session.root / "SOUL.md").symlink_to(session.root / "USER.md")
    assert session.read_prompt_notes(foreground=False) == {}
    with pytest.raises(ValueError, match="symbolic links"):
        session.read_prompt_notes(foreground=True)
    with pytest.raises(ValueError, match="symbolic links"):
        session.ensure_initialized(create_prompt_notes=True)


def test_memory_index_roundtrip_is_consolidation_only(consolidation: Vault, session: Vault, tmp_vault: Path) -> None:
    assert consolidation.read_memory_index() == ""
    with pytest.raises(PermissionError):
        session.write_memory_index("# Memory\n")

    path = consolidation.write_memory_index("# Memory\n\n- item\n")

    assert path == tmp_vault / MEMORY_INDEX_NAME
    assert consolidation.read_memory_index() == "# Memory\n\n- item\n"
    assert session.read_memory_index() == "# Memory\n\n- item\n"


def test_read_missing_note_raises(session: Vault) -> None:
    with pytest.raises(FileNotFoundError):
        session.read_note("missing.md")


def test_inbox_write_overwrites_and_keeps_long_japanese(session: Vault, tmp_vault: Path) -> None:
    path = session.write_note("00_inbox/深い/メモ.md", "first\n")

    assert path == tmp_vault / "00_inbox" / "深い" / "メモ.md"
    long_body = "\n".join(f"line {index} 長い行" for index in range(2000))
    session.write_note("00_inbox/深い/メモ.md", long_body)
    assert session.read_note("00_inbox/深い/メモ.md") == long_body


def test_handoff_write_has_no_line_cap(session: Vault) -> None:
    body = "\n".join(f"- item {index}" for index in range(5000))

    session.write_note("01_handoffs/handoff.md", body)

    assert session.read_note("01_handoffs/handoff.md") == body


def test_writes_leave_no_staging_files(session: Vault, tmp_vault: Path) -> None:
    session.write_note("00_inbox/a.md", "a")
    session.write_note("01_handoffs/b.md", "b")

    assert [path.name for path in tmp_vault.rglob(".tmp-*")] == []


def test_session_cannot_write_memory_or_index(session: Vault) -> None:
    for rel_path in ("10_memory/rules/x.md", "MEMORY.md", "notes/x.md"):
        with pytest.raises(PermissionError):
            session.write_note(rel_path, "nope")
        with pytest.raises(PermissionError):
            session.delete_note(rel_path)


def test_path_traversal_and_absolute_paths_are_rejected(session: Vault, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("secret\n", encoding="utf-8")

    for rel_path in ("../outside.md", "00_inbox/../../outside.md", str(outside)):
        with pytest.raises(ValueError):
            session.write_note(rel_path, "nope")
        with pytest.raises(ValueError):
            session.read_note(rel_path)


def test_symlinked_note_is_rejected(session: Vault, tmp_path: Path) -> None:
    target = tmp_path / "target.md"
    target.write_text("external\n", encoding="utf-8")
    (session.root / "00_inbox" / "link.md").symlink_to(target)

    with pytest.raises(ValueError):
        session.write_note("00_inbox/link.md", "through link")
    with pytest.raises(ValueError):
        session.read_note("00_inbox/link.md")
    assert target.read_text(encoding="utf-8") == "external\n"


def test_symlinked_directory_is_rejected_and_not_listed(session: Vault, tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    (external / "note.md").write_text("external\n", encoding="utf-8")
    (session.root / "00_inbox" / "link").symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError):
        session.write_note("00_inbox/link/new.md", "through link")
    with pytest.raises(ValueError):
        session.read_note("00_inbox/link/note.md")
    assert session.list_notes() == []
    assert not (external / "new.md").exists()


def test_list_notes_skips_links_and_non_markdown(session: Vault) -> None:
    session.write_note("00_inbox/b.md", "b")
    session.write_note("00_inbox/sub/a.md", "a")
    session.write_note("00_inbox/sub/ignore.txt", "text")

    assert [path.as_posix() for path in session.list_notes()] == ["00_inbox/b.md", "00_inbox/sub/a.md"]
    assert [path.as_posix() for path in session.list_notes("00_inbox")] == [
        "00_inbox/b.md",
        "00_inbox/sub/a.md",
    ]
    assert session.list_notes("missing") == []


def test_existing_notes_with_front_matter_stay_readable(session: Vault, tmp_vault: Path) -> None:
    legacy = "---\nid: 2025-01-01-legacy\ntype: rule\nstatus: unmerged\ncreated: 2025-01-01\n---\n# Legacy\n\nbody\n"
    (tmp_vault / "00_inbox" / "legacy.md").write_text(legacy, encoding="utf-8")

    assert session.read_note("00_inbox/legacy.md") == legacy
    assert session.read_memory_index() == ""


def test_delete_note_is_bounded(session: Vault) -> None:
    session.write_note("00_inbox/gone.md", "x")

    session.delete_note("00_inbox/gone.md")
    session.delete_note("00_inbox/gone.md")

    assert session.list_notes() == []


def test_consolidation_creates_memory_notes_without_overwriting(consolidation: Vault, session: Vault) -> None:
    path = consolidation.create_memory_note("10_memory/rules/2025-01-01-x.md", "note\n")

    assert path.is_file()
    with pytest.raises(FileExistsError):
        consolidation.create_memory_note("10_memory/rules/2025-01-01-x.md", "other\n")
    with pytest.raises(ValueError):
        consolidation.create_memory_note("00_inbox/x.md", "note\n")
    with pytest.raises(PermissionError):
        session.create_memory_note("10_memory/rules/2025-01-01-y.md", "note\n")


@pytest.mark.parametrize("name", ["00_inbox", "10_memory"])
def test_symlinked_layout_directory_is_rejected(tmp_path: Path, name: str) -> None:
    external = tmp_path / "external"
    external.mkdir()
    (tmp_path / "vault").mkdir()
    (tmp_path / "vault" / name).symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError):
        Vault(tmp_path / "vault").ensure_initialized()
    assert not list(external.iterdir())


def test_symlinked_vault_root_is_allowed(tmp_path: Path) -> None:
    target = tmp_path / "real-vault"
    target.mkdir()
    link = tmp_path / "vault-link"
    link.symlink_to(target, target_is_directory=True)
    vault = Vault(link, VaultRole.CONSOLIDATION)
    vault.ensure_initialized()

    vault.write_memory_index("# Memory\n")

    assert (target / MEMORY_INDEX_NAME).read_text(encoding="utf-8") == "# Memory\n"


def test_archive_note_moves_and_never_overwrites(consolidation: Vault, session: Vault) -> None:
    session.write_note("00_inbox/note.md", "one\n")
    (consolidation.root / "99_archive" / "note.md").write_text("older\n", encoding="utf-8")

    archived = consolidation.archive_note("00_inbox/note.md")

    assert archived.name == "note-2.md"
    assert archived.read_text(encoding="utf-8") == "one\n"
    assert (consolidation.root / "99_archive" / "note.md").read_text(encoding="utf-8") == "older\n"
    assert not (consolidation.root / "00_inbox" / "note.md").exists()

    with pytest.raises(PermissionError):
        session.archive_note("00_inbox/note.md")


def test_blank_template_spacing_does_not_add_prompt_content(session: Vault) -> None:
    session.ensure_initialized(create_prompt_notes=True)
    path = session.root / "SOUL.md"
    path.write_text("# Personality\n\n\n## Values  \n## Tone\n")
    assert session.read_prompt_notes(foreground=True) == {}
    path.write_text(path.read_text() + "Friendly")
    assert session.read_prompt_notes(foreground=True) == {"SOUL.md": path.read_text()}
