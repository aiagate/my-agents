from pathlib import Path

from flow_res import Ok

from my_agents.core.memory import DEFAULT_MEMORY_MD, DEFAULT_SOUL_MD, DEFAULT_USER_MD
from my_agents.core.types import AppErrorKind, MemoryEdit
from my_agents.shell.memory_workspace import MemoryWorkspace
from tests.helpers import assert_err


def _workspace(tmp_path: Path) -> MemoryWorkspace:
    return MemoryWorkspace(tmp_path / "data" / "memory")


def _initialized(tmp_path: Path) -> MemoryWorkspace:
    workspace = _workspace(tmp_path)
    assert isinstance(workspace.ensure_initialized(), Ok)
    return workspace


def _write(root: Path, rel_path: str, text: str) -> Path:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_ensure_initialized_creates_markdown_tree_once(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    first = workspace.ensure_initialized()

    assert isinstance(first, Ok)
    assert first.value is None
    root = tmp_path / "data" / "memory"
    assert (root / "daily").is_dir()
    assert (root / "notes").is_dir()
    assert (root / "SOUL.md").read_text(encoding="utf-8") == DEFAULT_SOUL_MD
    assert (root / "USER.md").read_text(encoding="utf-8") == DEFAULT_USER_MD
    assert (root / "MEMORY.md").read_text(encoding="utf-8") == DEFAULT_MEMORY_MD
    assert (tmp_path / "data" / ".memory.lock").exists()
    assert not (root / ".memory.lock").exists()

    (root / "SOUL.md").write_text("# Custom\n\nDo not replace me.\n", encoding="utf-8")
    second = workspace.ensure_initialized()

    assert isinstance(second, Ok)
    assert (root / "SOUL.md").read_text(encoding="utf-8") == (
        "# Custom\n\nDo not replace me.\n"
    )


def test_ensure_initialized_reports_unusable_data_dir(tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    workspace = MemoryWorkspace(blocker / "memory")

    assert_err(
        workspace.ensure_initialized(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot initialize memory directory",
    )


def test_read_standing_returns_soul_and_summary(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "USER.md", "# USER\n\n- likes tea\n")
    _write(root, "MEMORY.md", "# MEMORY\n\n## Facts\n\n- works remotely\n")
    standing = workspace.read_standing()

    assert isinstance(standing, Ok)
    assert standing.value.soul.name == "Sora"
    assert standing.value.soul.body == DEFAULT_SOUL_MD.strip()
    assert standing.value.user_md == "# USER\n\n- likes tea\n"
    assert standing.value.memory_md == "# MEMORY\n\n## Facts\n\n- works remotely\n"
    defaults = _initialized(tmp_path / "fresh").read_standing()
    assert isinstance(defaults, Ok)
    assert defaults.value.user_md == DEFAULT_USER_MD


def test_read_standing_rejects_missing_empty_and_invalid_soul(tmp_path: Path) -> None:
    root = tmp_path / "data" / "memory"
    root.mkdir(parents=True)
    missing = MemoryWorkspace(root)

    assert_err(
        missing.read_standing(),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Memory file not found: SOUL.md",
    )

    _write(root, "SOUL.md", "   \n")
    assert_err(
        missing.read_standing(),
        kind=AppErrorKind.VALIDATION,
        message_contains="Soul document is empty.",
    )

    _write(root, "SOUL.md", "Sora without a heading\n")
    assert_err(
        missing.read_standing(),
        kind=AppErrorKind.VALIDATION,
        message_contains="needs a '# <name>' heading",
    )


def test_read_standing_rejects_unreadable_and_escaping_files(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    (root / "SOUL.md").unlink()
    (root / "SOUL.md").mkdir()

    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file SOUL.md",
    )

    (root / "SOUL.md").rmdir()
    outside = tmp_path / "outside-soul.md"
    outside.write_text("# Outside\n", encoding="utf-8")
    (root / "SOUL.md").symlink_to(outside)
    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.VALIDATION,
        message_contains="escapes the memory directory",
    )

    (root / "SOUL.md").unlink()
    (root / "SOUL.md").write_text(DEFAULT_SOUL_MD, encoding="utf-8")
    (root / "USER.md").unlink()
    (root / "USER.md").mkdir()
    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file USER.md",
    )


def test_read_optional_handles_missing_invalid_and_escaping_paths(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/extra.md", "extra\n")

    assert workspace.read_optional("notes/extra.md") == Ok("extra\n")
    assert workspace.read_optional("notes/missing.md") == Ok("")
    assert_err(
        workspace.read_optional("../outside.md"),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-normal segment",
    )
    assert_err(
        workspace.read_optional("/absolute.md"),
        kind=AppErrorKind.VALIDATION,
        message_contains="must be relative",
    )

    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(outside)
    assert_err(
        workspace.read_optional("escape.md"),
        kind=AppErrorKind.VALIDATION,
        message_contains="escapes the memory directory",
    )


def test_list_files_returns_sizes_and_headings(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "daily/2026-05-01.md", "# Daily\n\n## Morning\n\n- tea\n")
    _write(root, "notes/beta.md", "# Beta\n\n## Design\n\n### Detail\n")

    listed = workspace.list_files()

    assert isinstance(listed, Ok)
    assert [entry[0] for entry in listed.value] == [
        "MEMORY.md",
        "SOUL.md",
        "USER.md",
        "daily/2026-05-01.md",
        "notes/beta.md",
    ]
    daily = listed.value[3]
    assert daily[1] == len("# Daily\n\n## Morning\n\n- tea\n")
    assert daily[2] == ("Morning",)
    beta = listed.value[4]
    assert beta[2] == ("Design",)

    filtered = workspace.list_files("daily/")
    assert isinstance(filtered, Ok)
    assert [entry[0] for entry in filtered.value] == ["daily/2026-05-01.md"]


def test_list_files_rejects_invalid_prefix_and_unreadable_files(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"

    assert_err(
        workspace.list_files("../"),
        kind=AppErrorKind.VALIDATION,
        message_contains="Memory path prefix is invalid",
    )

    (root / "bad.md").write_bytes(b"\xff")
    assert_err(
        workspace.list_files("bad"),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file bad.md",
    )

    (root / "bad.md").unlink()
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(outside)
    assert_err(
        workspace.list_files(),
        kind=AppErrorKind.STORAGE,
        message_contains="escapes the memory directory",
    )


def test_grep_matches_case_insensitively_with_context(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(
        root,
        "notes/alpha.md",
        "# Alpha\n"
        "target first\n"
        "context one\n"
        "context two\n"
        "\n"
        "## Section\n"
        "Target second\n",
    )

    matched = workspace.grep("target", context_lines=1)

    assert isinstance(matched, Ok)
    assert matched.value == (
        "notes/alpha.md:L1: # Alpha\n"
        "notes/alpha.md:L2: target first\n"
        "notes/alpha.md:L3: context one",
        "notes/alpha.md:L6: ## Section\nnotes/alpha.md:L7: Target second",
    )

    limited = workspace.grep("TARGET", context_lines=0, limit=1)
    assert limited == Ok(("notes/alpha.md:L2: target first",))

    no_match = workspace.grep("nothing-here")
    assert no_match == Ok(())
    prefixed = workspace.grep("target", path_prefix="daily/")
    assert prefixed == Ok(())


def test_grep_rejects_invalid_arguments_and_reports_storage_errors(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"

    assert_err(
        workspace.grep("   "),
        kind=AppErrorKind.VALIDATION,
        message_contains="Search pattern is empty",
    )
    assert_err(
        workspace.grep("target", context_lines=-1),
        kind=AppErrorKind.VALIDATION,
        message_contains="context_lines must be non-negative",
    )
    assert_err(
        workspace.grep("target", limit=0),
        kind=AppErrorKind.VALIDATION,
        message_contains="limit must be positive",
    )
    assert_err(
        workspace.grep("target", path_prefix="./"),
        kind=AppErrorKind.VALIDATION,
        message_contains="Memory path prefix is invalid",
    )

    (root / "bad.md").write_bytes(b"\xff")
    assert_err(
        workspace.grep("target"),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file bad.md",
    )


def test_grep_bounds_total_bytes_and_reports_workspace_errors(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/large.md", f"{'x' * 17_000} needle\n")

    assert workspace.grep("needle") == Ok(())

    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(outside)
    assert_err(
        workspace.grep("needle"),
        kind=AppErrorKind.STORAGE,
        message_contains="escapes the memory directory",
    )


def test_read_lines_returns_numbered_ranges_with_caps(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    lines = [f"line {number}" for number in range(1, 251)]
    _write(root, "notes/lines.md", "\n".join(lines) + "\n")

    default_range = workspace.read_lines("notes/lines.md")
    assert isinstance(default_range, Ok)
    rendered = default_range.value.split("\n")
    assert len(rendered) == 120
    assert rendered[0] == "L1: line 1"
    assert rendered[-1] == "L120: line 120"

    capped = workspace.read_lines("notes/lines.md", start_line=1, end_line=1000)
    assert isinstance(capped, Ok)
    assert len(capped.value.split("\n")) == 200
    assert workspace.read_lines("notes/lines.md", start_line=300, end_line=400) == Ok(
        ""
    )
    partial = workspace.read_lines("notes/lines.md", start_line=10, end_line=12)
    assert partial == Ok("L10: line 10\nL11: line 11\nL12: line 12")


def test_read_lines_enforces_byte_budget_and_argument_validation(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(
        root,
        "notes/wide.md",
        "\n".join(f"{number:03d}-{'y' * 400}" for number in range(1, 101)) + "\n",
    )

    bounded = workspace.read_lines("notes/wide.md", start_line=1, end_line=100)
    assert isinstance(bounded, Ok)
    assert 0 < len(bounded.value.encode("utf-8")) <= 16 * 1024
    assert len(bounded.value.split("\n")) < 100

    assert_err(
        workspace.read_lines("notes/wide.md", start_line=0),
        kind=AppErrorKind.VALIDATION,
        message_contains="start_line must be at least 1",
    )
    assert_err(
        workspace.read_lines("notes/wide.md", start_line=5, end_line=4),
        kind=AppErrorKind.VALIDATION,
        message_contains="end_line must be at least start_line",
    )
    assert_err(
        workspace.read_lines("notes/missing.md"),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Memory file not found: notes/missing.md",
    )
    assert_err(
        workspace.read_lines("../outside.md"),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-normal segment",
    )

    (root / "bad.md").write_bytes(b"\xff")
    assert_err(
        workspace.read_lines("bad.md"),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file bad.md",
    )


def test_memory_edits_can_change_personality_and_keep_unrelated_text(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    assert workspace.apply_edit(
        MemoryEdit(path="SOUL.md", before="# Sora", after="# Hana")
    ) == Ok(None)
    assert workspace.apply_edit(
        MemoryEdit(
            path="notes/interview/prep.md", before=None, after="Bring a portfolio."
        )
    ) == Ok(None)
    assert workspace.apply_edit(
        MemoryEdit(path="notes/interview/prep.md", before=None, after="Plan travel.")
    ) == Ok(None)
    assert workspace.apply_edit(
        MemoryEdit(
            path="notes/interview/prep.md",
            before="portfolio",
            after="printed portfolio",
        )
    ) == Ok(None)
    standing = workspace.read_standing()
    assert isinstance(standing, Ok)
    assert standing.value.soul.name == "Hana"
    assert "対話方針" in standing.value.soul.body
    assert workspace.read_optional("notes/interview/prep.md") == Ok(
        "Bring a printed portfolio.\n\nPlan travel.\n"
    )


def test_memory_edit_rejects_missing_excerpt_invalid_personality_and_failed_writes(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    assert_err(
        workspace.apply_edit(
            MemoryEdit(path="MEMORY.md", before="missing", after="new")
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="missing or ambiguous",
    )
    assert_err(
        workspace.apply_edit(MemoryEdit(path="SOUL.md", before="# Sora", after="Sora")),
        kind=AppErrorKind.VALIDATION,
        message_contains="needs a '# <name>' heading",
    )
    assert_err(
        workspace.apply_edit(MemoryEdit(path="../escape.md", before=None, after="new")),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-normal segment",
    )
    root = tmp_path / "data" / "memory"
    (root / "blocked").write_text("not a directory")
    assert_err(
        workspace.apply_edit(
            MemoryEdit(path="blocked/new.md", before=None, after="new")
        ),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot write memory file",
    )
    assert workspace.read_optional("SOUL.md") == Ok(DEFAULT_SOUL_MD)
    assert workspace.read_optional("MEMORY.md") == Ok(DEFAULT_MEMORY_MD)


def test_workspace_reports_broken_summary_and_broken_note(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    (root / "MEMORY.md").write_bytes(b"\xff")
    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file MEMORY.md",
    )
    assert_err(
        workspace.apply_edit(MemoryEdit(path="MEMORY.md", before=None, after="new")),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file MEMORY.md",
    )
    (root / "MEMORY.md").unlink()
    (root / "dangling.md").symlink_to(root / "missing.md")
    assert_err(
        workspace.list_files(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file metadata",
    )


def test_workspace_ignores_non_markdown_and_hidden_files(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    assert workspace.list_files() == Ok(())
    root = tmp_path / "data" / "memory"
    _write(root, ".hidden.md", "hidden")
    _write(root, ".hidden/note.md", "hidden")
    _write(root, "notes/file.txt", "hidden")
    assert workspace.apply_edit(
        MemoryEdit(path="notes/blank.md", before=None, after="")
    ) == Ok(None)
    assert workspace.list_files() == Ok((("notes/blank.md", 0, ()),))


def test_invalid_unicode_write_preserves_existing_file_and_removes_tempfile(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    before = set(root.iterdir())
    assert_err(
        workspace.apply_edit(MemoryEdit(path="MEMORY.md", before=None, after="\ud800")),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot write memory file",
    )
    assert workspace.read_optional("MEMORY.md") == Ok(DEFAULT_MEMORY_MD)
    assert set(root.iterdir()) == before


def test_unusable_memory_lock_reports_write_failure(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    lock = tmp_path / "data" / ".memory.lock"
    lock.unlink()
    lock.mkdir()
    assert_err(
        workspace.apply_edit(MemoryEdit(path="MEMORY.md", before=None, after="new")),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot write memory file",
    )
    assert workspace.read_optional("MEMORY.md") == Ok(DEFAULT_MEMORY_MD)
