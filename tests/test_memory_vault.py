"""Tests for the Obsidian vault memory layer."""

import shutil
import subprocess
from pathlib import Path

import pytest

from my_agents.memory import (
    NoteDocument,
    NoteFrontMatter,
    VaultAdapter,
    VaultRole,
    init_vault,
    parse_note,
    render_note,
)
from my_agents.result import Err, Ok

_VAULT_DIRS = (
    "00_inbox",
    "01_handoffs",
    "10_memory/decisions",
    "10_memory/rules",
    "10_memory/mistakes",
    "90_templates",
    "99_archive",
)


def _frontmatter(
    note_id: str = "2025-01-01-example",
    note_type: str = "rule",
    status: str = "active",
) -> NoteFrontMatter:
    return NoteFrontMatter(
        id=note_id,
        type=note_type,  # type: ignore[arg-type]
        area="testing",
        status=status,  # type: ignore[arg-type]
        created="2025-01-01",
    )


def _note(
    title: str = "Example rule",
    body: str = "## Why\nBecause.\n\n## How to apply\nAlways.",
    *,
    note_id: str = "2025-01-01-example",
    note_type: str = "rule",
    status: str = "active",
) -> NoteDocument:
    full_body = f"# {title}\n\n{body}" if body else f"# {title}"
    return NoteDocument(
        frontmatter=_frontmatter(note_id, note_type, status),
        body=full_body,
    )


@pytest.fixture
def vault(tmp_vault: Path) -> Path:
    result = init_vault(tmp_vault)
    assert isinstance(result, Ok)
    return result.value


@pytest.fixture
def session(vault: Path) -> VaultAdapter:
    return VaultAdapter(vault, VaultRole.SESSION)


@pytest.fixture
def consolidation(vault: Path) -> VaultAdapter:
    return VaultAdapter(vault, VaultRole.CONSOLIDATION)


def test_adapter_role_is_public(
    session: VaultAdapter, consolidation: VaultAdapter
) -> None:
    assert session.role == VaultRole.SESSION
    assert consolidation.role == VaultRole.CONSOLIDATION


def test_parse_and_render_round_trip() -> None:
    text = """---
id: "2025-01-01-example"
type: rule
area: "testing"
status: active
created: "2025-01-01"
replaced_by: ""
source: "session"
---
# Example rule

## Why
Because.

## How to apply
Always.
"""

    parsed = parse_note(text)

    assert isinstance(parsed, Ok)
    note = parsed.value
    assert note.frontmatter.id == "2025-01-01-example"
    assert note.frontmatter.type == "rule"
    assert note.title == "Example rule"
    assert "## Why" in note.body

    again = parse_note(render_note(note))
    assert isinstance(again, Ok)
    assert again.value.frontmatter == note.frontmatter
    assert again.value.title == note.title
    assert again.value.body == note.body.rstrip("\n")


@pytest.mark.parametrize(
    "text",
    [
        "no front matter\n",
        "---\nid: [unclosed\n---\n# title\n",
        "---\nid: x\ntype: nope\narea: a\nstatus: active\ncreated: '2025-01-01'\n---\n",
        "---\nid: x\ntype: rule\narea: a\nstatus: nope\ncreated: '2025-01-01'\n---\n",
        "---\nid: x\ntype: rule\narea: a\nstatus: active\ncreated: '2025-1-1'\n---\n",
        "---\nid: x\ntype: rule\narea: a\nstatus: active\ncreated: '2025-02-30'\n---\n",
        "---\nid: x\ntype: rule\narea: a\nstatus: active\n---\n",
    ],
)
def test_parse_rejects_invalid_notes(text: str) -> None:
    result = parse_note(text)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_note"


def test_parse_accepts_unquoted_yaml_date() -> None:
    text = (
        "---\nid: x\ntype: rule\narea: a\nstatus: active\n"
        "created: 2025-01-01\n---\n# t\n"
    )

    result = parse_note(text)

    assert isinstance(result, Ok)
    assert result.value.frontmatter.created == "2025-01-01"


def test_init_vault_creates_layout_and_never_overwrites(vault: Path) -> None:
    for name in _VAULT_DIRS:
        assert (vault / name).is_dir()
    assert (vault / "90_templates" / "note_template.md").is_file()
    assert (vault / "90_templates" / "handoff_template.md").is_file()
    assert (vault / ".git").is_dir()
    assert (vault / "MEMORY.md").is_file()
    assert (vault / "MEMORY.md").read_text(encoding="utf-8") == "# Memory\n\n"
    if shutil.which("git"):
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=vault,
            capture_output=True,
            check=False,
        )
        assert head.returncode == 0

    (vault / "MEMORY.md").write_text("custom index\n", encoding="utf-8")
    template = vault / "90_templates" / "note_template.md"
    template.write_text("custom template\n", encoding="utf-8")
    assert isinstance(init_vault(vault), Ok)
    assert (vault / "MEMORY.md").read_text(encoding="utf-8") == "custom index\n"
    assert template.read_text(encoding="utf-8") == "custom template\n"


def test_init_vault_regenerates_a_lost_memory_index(tmp_vault: Path) -> None:
    created = init_vault(tmp_vault)
    assert isinstance(created, Ok)
    vault = created.value
    consolidation = VaultAdapter(vault, VaultRole.CONSOLIDATION)
    note = _note(note_id="2025-01-01-rule")
    assert isinstance(consolidation.promote_memory(note), Ok)
    (vault / "MEMORY.md").unlink()

    recovered = init_vault(vault)

    assert isinstance(recovered, Ok)
    index = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert index.startswith("# Memory\n\n")
    assert "- [2025-01-01-rule] (rule/testing) Example rule" in index
    assert "`10_memory/rules/2025-01-01-rule.md`" in index


def test_vault_root_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "real-vault"
    assert isinstance(init_vault(target), Ok)
    link = tmp_path / "vault-link"
    link.symlink_to(target, target_is_directory=True)

    session = VaultAdapter(link, VaultRole.SESSION)
    listed = session.list_active_memories()
    assert isinstance(listed, Err)
    assert listed.error.code == "invalid_path"

    reinitialized = init_vault(link)
    assert isinstance(reinitialized, Err)
    assert reinitialized.error.code == "invalid_path"
    assert reinitialized.error.message == "vault root must not be a symlink"


def test_session_role_is_denied_batch_operations(
    session: VaultAdapter, vault: Path
) -> None:
    inbox_file = vault / "00_inbox" / "pending.md"
    inbox_file.write_text(render_note(_note(status="unmerged")), encoding="utf-8")
    note = _note()

    results = [
        session.promote_memory(note),
        session.mark_replaced("2025-01-01-example", "2025-01-02-new"),
        session.regenerate_memory_index(),
        session.archive_inbox_file(inbox_file),
    ]

    for result in results:
        assert isinstance(result, Err)
        assert result.error.code == "permission_denied"
    assert inbox_file.exists()


def test_append_inbox_requires_unmerged_and_creates_only_new(
    session: VaultAdapter, vault: Path
) -> None:
    rejected = session.append_inbox("active", _note())
    assert isinstance(rejected, Err)
    assert rejected.error.code == "invalid_note"
    assert not (vault / "00_inbox" / "active.md").exists()

    created = session.append_inbox("first", _note(status="unmerged"))
    assert isinstance(created, Ok)
    assert created.value == vault / "00_inbox" / "first.md"
    original = created.value.read_text(encoding="utf-8")
    assert parse_note(original).is_ok()  # type: ignore[union-attr]

    duplicate = session.append_inbox("first", _note(status="unmerged"))
    assert isinstance(duplicate, Err)
    assert duplicate.error.code == "already_exists"
    assert created.value.read_text(encoding="utf-8") == original


def test_append_inbox_and_handoff_reject_traversal(
    session: VaultAdapter, vault: Path
) -> None:
    for slug in ("../escape", "a/b", "..", ""):
        result = session.append_inbox(slug, _note(status="unmerged"))
        assert isinstance(result, Err)
        assert result.error.code == "invalid_path"
    assert not (vault.parent / "escape.md").exists()

    for filename in ("../escape.md", "sub/escape.md", ".."):
        result = session.write_handoff(filename, "line\n")
        assert isinstance(result, Err)
        assert result.error.code == "invalid_path"


def test_write_handoff_enforces_40_lines(session: VaultAdapter, vault: Path) -> None:
    forty = "\n".join(f"line {index}" for index in range(40))
    assert isinstance(session.write_handoff("ok.md", forty), Ok)

    forty_one = "\n".join(f"line {index}" for index in range(41))
    result = session.write_handoff("too_long.md", forty_one)

    assert isinstance(result, Err)
    assert result.error.code == "handoff_too_long"
    assert not (vault / "01_handoffs" / "too_long.md").exists()


def test_handoffs_symlink_is_rejected(session: VaultAdapter, vault: Path) -> None:
    rules = vault / "10_memory" / "rules"
    handoffs = vault / "01_handoffs"
    shutil.rmtree(handoffs)
    handoffs.symlink_to(rules, target_is_directory=True)

    written = session.write_handoff("note.md", "line\n")

    assert isinstance(written, Err)
    assert written.error.code == "invalid_path"
    assert not (rules / "note.md").exists()

    reinitialized = init_vault(vault)
    assert isinstance(reinitialized, Err)
    assert reinitialized.error.code == "invalid_path"


def test_symlinks_are_rejected(
    session: VaultAdapter, vault: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text(render_note(_note(status="unmerged")), encoding="utf-8")
    (vault / "00_inbox" / "link.md").symlink_to(outside)
    (vault / "10_memory" / "rules" / "link.md").symlink_to(outside)
    (vault / "01_handoffs" / "link.md").symlink_to(outside)
    (vault / "MEMORY.md").unlink()
    (vault / "MEMORY.md").symlink_to(outside)

    inbox = session.list_unmerged_inbox()
    assert isinstance(inbox, Err)
    assert inbox.error.code == "invalid_path"

    memories = session.list_active_memories()
    assert isinstance(memories, Err)
    assert memories.error.code == "invalid_path"

    handoff = session.write_handoff("link.md", "line\n")
    assert isinstance(handoff, Err)
    assert handoff.error.code == "invalid_path"

    index = session.read_memory_index()
    assert isinstance(index, Err)
    assert index.error.code == "invalid_path"
    assert outside.read_text(encoding="utf-8").startswith("---")


def test_read_memory_index_reports_missing(session: VaultAdapter, vault: Path) -> None:
    (vault / "MEMORY.md").unlink()

    result = session.read_memory_index()

    assert isinstance(result, Err)
    assert result.error.code == "memory_index_missing"
    assert result.error.message == "MEMORY.md is missing"


def test_mark_replaced_keeps_file_and_updates_index(
    consolidation: VaultAdapter, vault: Path
) -> None:
    old = _note(note_id="2025-01-01-old", status="active")
    new = _note(
        note_id="2025-01-02-new",
        title="New rule",
        body="## Why\nChanged.",
        status="active",
    )
    old_path = consolidation.promote_memory(old)
    new_path = consolidation.promote_memory(new)
    assert isinstance(old_path, Ok)
    assert isinstance(new_path, Ok)
    assert old_path.value == vault / "10_memory" / "rules" / "2025-01-01-old.md"
    assert isinstance(consolidation.regenerate_memory_index(), Ok)
    index_before = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert "[2025-01-01-old]" in index_before

    replaced = consolidation.mark_replaced("2025-01-01-old", "2025-01-02-new")

    assert isinstance(replaced, Ok)
    assert old_path.value.exists()
    parsed = parse_note(old_path.value.read_text(encoding="utf-8"), old_path.value)
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "replaced"
    assert parsed.value.frontmatter.replaced_by == "2025-01-02-new"

    assert isinstance(consolidation.regenerate_memory_index(), Ok)
    index_after = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert "[2025-01-01-old]" not in index_after
    assert (
        "- [2025-01-02-new] (rule/testing) New rule — "
        "`10_memory/rules/2025-01-02-new.md`" in index_after
    )
    missing = consolidation.mark_replaced("missing", "2025-01-02-new")
    assert isinstance(missing, Err)
    assert missing.error.code == "not_found"


def test_list_all_memory_ids_includes_replaced(
    consolidation: VaultAdapter,
) -> None:
    old = _note(note_id="2025-01-01-old")
    new = _note(note_id="2025-01-02-new")
    assert isinstance(consolidation.promote_memory(old), Ok)
    assert isinstance(consolidation.promote_memory(new), Ok)
    assert isinstance(
        consolidation.mark_replaced("2025-01-01-old", "2025-01-02-new"), Ok
    )

    result = consolidation.list_all_memory_ids()

    assert isinstance(result, Ok)
    assert result.value == {"2025-01-01-old", "2025-01-02-new"}


def test_consolidation_promote_and_archive(
    consolidation: VaultAdapter, vault: Path
) -> None:
    assert isinstance(consolidation.append_inbox("memo", _note(status="unmerged")), Ok)
    promoted = consolidation.promote_memory(_note(note_type="mistake", status="active"))
    assert isinstance(promoted, Ok)
    assert promoted.value.parent == vault / "10_memory" / "mistakes"
    duplicate = consolidation.promote_memory(
        _note(note_type="mistake", status="active")
    )
    assert isinstance(duplicate, Err)
    assert duplicate.error.code == "already_exists"

    inbox_file = vault / "00_inbox" / "memo.md"
    archived = consolidation.archive_inbox_file(inbox_file)
    assert isinstance(archived, Ok)
    assert not inbox_file.exists()
    assert archived.value == vault / "99_archive" / "memo.md"

    inbox_file.write_text("again\n", encoding="utf-8")
    second = consolidation.archive_inbox_file(inbox_file)
    assert isinstance(second, Ok)
    assert second.value.name == "memo-2.md"
    assert (vault / "99_archive" / "memo.md").read_text(encoding="utf-8") != "again\n"


def test_init_vault_commits_only_managed_files(tmp_vault: Path) -> None:
    tmp_vault.mkdir(parents=True, exist_ok=True)
    (tmp_vault / "unrelated.txt").write_text("leave untracked\n", encoding="utf-8")

    created = init_vault(tmp_vault)

    assert isinstance(created, Ok)
    committed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=created.value,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert set(committed) == {
        "MEMORY.md",
        "90_templates/handoff_template.md",
        "90_templates/note_template.md",
    }
    assert "unrelated.txt" not in committed


@pytest.mark.parametrize(
    ("markdown_body", "expected_title"),
    [
        ("## Findings\nDetails.", "Findings"),
        ("\n## Findings\nDetails.", "Findings"),
        ("Just a fact.\nMore detail.", "Just a fact."),
        ("", ""),
    ],
)
def test_parse_and_render_preserves_flexible_markdown(
    markdown_body: str, expected_title: str
) -> None:
    raw = (
        "---\n"
        'id: "2025-01-01-flex"\n'
        "type: reference\n"
        'area: "testing"\n'
        "status: active\n"
        'created: "2025-01-01"\n'
        'replaced_by: ""\n'
        'source: "session"\n'
        "---\n" + (f"{markdown_body}\n" if markdown_body else "")
    )
    parsed = parse_note(raw)
    assert isinstance(parsed, Ok)
    assert parsed.value.body == markdown_body
    assert parsed.value.title == expected_title

    rendered = render_note(parsed.value)
    assert rendered.endswith(f"---\n{markdown_body}\n" if markdown_body else "---\n")
    again = parse_note(rendered)
    assert isinstance(again, Ok)
    assert again.value.body == markdown_body


def test_mark_replaced_and_index_handle_flexible_bodies(
    consolidation: VaultAdapter, vault: Path
) -> None:
    h2_note = NoteDocument(
        frontmatter=_frontmatter(note_id="2025-01-01-h2", note_type="reference"),
        body="## Findings\nDetails.",
    )
    empty_note = NoteDocument(
        frontmatter=_frontmatter(note_id="2025-01-01-empty", note_type="reference"),
        body="",
    )
    promoted = consolidation.promote_memory(h2_note)
    assert isinstance(promoted, Ok)
    assert isinstance(consolidation.promote_memory(empty_note), Ok)

    assert isinstance(consolidation.regenerate_memory_index(), Ok)
    index = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert "- [2025-01-01-h2] (reference/testing) Findings —" in index
    assert "- [2025-01-01-empty] (reference/testing) 2025-01-01-empty —" in index

    replaced = consolidation.mark_replaced("2025-01-01-h2", "2025-01-02-next")
    assert isinstance(replaced, Ok)
    reloaded = parse_note(promoted.value.read_text(encoding="utf-8"), promoted.value)
    assert isinstance(reloaded, Ok)
    assert reloaded.value.body == "## Findings\nDetails."
    assert not reloaded.value.body.startswith("# ")
