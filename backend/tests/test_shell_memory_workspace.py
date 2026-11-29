import errno
from pathlib import Path
from unittest.mock import patch

from flow_res import Ok

from my_agents.core.memory import DEFAULT_MEMORY_MD, DEFAULT_SOUL_MD, DEFAULT_USER_MD
from my_agents.core.types import AppErrorKind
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


def test_read_standing_returns_soul_and_optional_documents(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "USER.md", "# USER\n\n- likes tea\n")
    _write(root, "MEMORY.md", "# MEMORY\n\n## Facts\n\n- works remotely\n")
    _write(
        root,
        "PROACTIVE_PREFERENCES.md",
        "# PROACTIVE\n\n- quiet mornings\n",
    )

    standing = workspace.read_standing()

    assert isinstance(standing, Ok)
    assert standing.value.soul.name == "Sora"
    assert standing.value.soul.body == DEFAULT_SOUL_MD.strip()
    assert standing.value.user_md == "# USER\n\n- likes tea\n"
    assert standing.value.memory_md == "# MEMORY\n\n## Facts\n\n- works remotely\n"
    assert (
        standing.value.proactive_preferences_md == "# PROACTIVE\n\n- quiet mornings\n"
    )

    defaults = _initialized(tmp_path / "fresh").read_standing()
    assert isinstance(defaults, Ok)
    assert defaults.value.user_md == DEFAULT_USER_MD
    assert defaults.value.proactive_preferences_md == ""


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


def test_write_files_atomic_writes_all_updates(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"

    result = workspace.write_files_atomic(
        (
            ("notes/alpha.md", "# Alpha\n"),
            ("daily/2026-05-01.md", "# 2026-05-01\n\n- entry\n"),
        )
    )

    assert isinstance(result, Ok)
    assert result.value is None
    assert (root / "notes" / "alpha.md").read_text(encoding="utf-8") == "# Alpha\n"
    assert (root / "daily" / "2026-05-01.md").read_text(encoding="utf-8") == (
        "# 2026-05-01\n\n- entry\n"
    )
    assert workspace.write_files_atomic(()) == Ok(None)


def test_write_files_atomic_rejects_soul_and_invalid_paths_before_writing(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"

    for rel_path in ("SOUL.md", "soul.md", "Soul.md"):
        assert_err(
            workspace.write_files_atomic(((rel_path, "# Replaced\n"),)),
            kind=AppErrorKind.VALIDATION,
            message_contains="SOUL.md is read-only.",
        )
    (root / "notes" / "soul-link.md").symlink_to(root / "SOUL.md")
    assert_err(
        workspace.write_files_atomic((("notes/soul-link.md", "# Replaced\n"),)),
        kind=AppErrorKind.VALIDATION,
        message_contains="SOUL.md is read-only.",
    )
    assert_err(
        workspace.write_files_atomic(
            (("notes/written.md", "content\n"), ("notes/missing.txt", "bad"))
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="must end with '.md'",
    )
    assert not (root / "notes" / "written.md").exists()
    assert (root / "SOUL.md").read_text(encoding="utf-8") == DEFAULT_SOUL_MD
    assert (root / "notes" / "soul-link.md").read_text(
        encoding="utf-8"
    ) == DEFAULT_SOUL_MD


def test_write_files_atomic_reports_lock_and_write_failures(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"

    with patch("fcntl.flock", side_effect=OSError(errno.ENOLCK, "no locks")):
        assert_err(
            workspace.write_files_atomic((("notes/locked.md", "locked\n"),)),
            kind=AppErrorKind.STORAGE,
            message_contains="no locks",
        )

    with patch(
        "tempfile.NamedTemporaryFile",
        side_effect=OSError(errno.EACCES, "temp denied"),
    ):
        assert_err(
            workspace.write_files_atomic((("notes/temp.md", "x\n"),)),
            kind=AppErrorKind.STORAGE,
            message_contains="temp denied",
        )

    assert_err(
        workspace.write_files_atomic((("notes/surrogate.md", "\ud800"),)),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot write memory file",
    )
    assert (root / "notes" / "surrogate.md").exists() is False
    assert sorted(path.name for path in (root / "notes").iterdir()) == []


def test_write_files_atomic_creates_missing_subdirectories(tmp_path: Path) -> None:
    root = tmp_path / "data" / "memory"
    root.mkdir(parents=True)
    (root / "SOUL.md").write_text("# Manual\n", encoding="utf-8")
    workspace = MemoryWorkspace(root)

    result = workspace.write_files_atomic(
        (
            ("notes/deeper/nested.md", "nested\n"),
            ("daily/2026-05-02.md", "# day\n"),
        )
    )

    assert result == Ok(None)
    assert (root / "notes" / "deeper" / "nested.md").read_text(
        encoding="utf-8"
    ) == "nested\n"
    assert (root / "daily" / "2026-05-02.md").read_text(encoding="utf-8") == "# day\n"


def test_iter_markdown_files_walks_visible_nested_files(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "daily/2026-05-01.md", "# Daily\n")
    _write(root, ".hidden.md", "hidden\n")
    _write(root, ".secret/nested.md", "hidden dir\n")
    _write(root, "notes/raw.txt", "ignored\n")
    expected = _write(root, "notes/beta.md", "# Beta\n")

    listed = workspace.iter_markdown_files()

    assert isinstance(listed, Ok)
    rel_paths = [entry[0] for entry in listed.value]
    assert rel_paths == [
        "MEMORY.md",
        "SOUL.md",
        "USER.md",
        "daily/2026-05-01.md",
        "notes/beta.md",
    ]
    beta = listed.value[-1]
    assert beta[1] == expected
    assert beta[2] > 0
    assert beta[3] == len("# Beta\n")
    assert MemoryWorkspace(tmp_path / "absent").iter_markdown_files() == Ok(())


def test_iter_markdown_files_rejects_escaping_and_broken_links(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(outside)

    assert_err(
        workspace.iter_markdown_files(),
        kind=AppErrorKind.VALIDATION,
        message_contains="escapes the memory directory",
    )

    (root / "escape.md").unlink()
    (root / "broken.md").symlink_to(root / "gone.md")
    assert_err(
        workspace.iter_markdown_files(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file metadata",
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
        kind=AppErrorKind.VALIDATION,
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
        kind=AppErrorKind.VALIDATION,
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


def test_read_snapshot_reports_existence_and_read_errors(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "notes/a.md", "# A\n")

    assert workspace.read_snapshot("notes/a.md") == Ok((True, "# A\n"))
    assert workspace.read_snapshot("notes/missing.md") == Ok((False, ""))
    assert_err(
        workspace.read_snapshot("../outside.md"),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-normal segment",
    )
    (root / "notes" / "binary.md").write_bytes(b"\xff\xfe")
    assert_err(
        workspace.read_snapshot("notes/binary.md"),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file",
    )


def test_remove_files_deletes_targets_and_rejects_invalid_paths(
    tmp_path: Path,
) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    target = _write(root, "notes/a.md", "# A\n")

    assert workspace.remove_files(("notes/a.md",)) == Ok(None)
    assert not target.exists()
    assert workspace.remove_files(("notes/missing.md",)) == Ok(None)
    assert_err(
        workspace.remove_files(("../outside.md",)),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-normal segment",
    )
    assert_err(
        workspace.remove_files(("SOUL.md",)),
        kind=AppErrorKind.VALIDATION,
        message_contains="SOUL.md is read-only.",
    )
    (root / "notes" / "directory.md").mkdir()
    assert_err(
        workspace.remove_files(("notes/directory.md",)),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot remove memory file",
    )
