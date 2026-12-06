from pathlib import Path
from typing import IO, Literal

import pytest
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


def test_ensure_initialized_creates_and_repairs_markdown_tree(tmp_path: Path) -> None:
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
    assert "## 対話方針" in DEFAULT_SOUL_MD
    assert "## 人格の育て方" in DEFAULT_SOUL_MD
    assert "## 安全境界" not in DEFAULT_SOUL_MD

    (root / "SOUL.md").write_text("# Custom\n\nDo not replace me.\n", encoding="utf-8")
    (root / "USER.md").write_text("", encoding="utf-8")
    (root / "MEMORY.md").unlink()
    second = workspace.ensure_initialized()

    assert isinstance(second, Ok)
    assert (root / "SOUL.md").read_text(encoding="utf-8") == (
        "# Custom\n\nDo not replace me.\n"
    )
    assert (root / "USER.md").read_text(encoding="utf-8") == ""
    assert (root / "MEMORY.md").read_text(encoding="utf-8") == DEFAULT_MEMORY_MD


def test_ensure_initialized_reports_unusable_data_dir(tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    workspace = MemoryWorkspace(blocker / "memory")

    assert_err(
        workspace.ensure_initialized(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot initialize memory directory",
    )


def test_ensure_initialized_preserves_file_created_during_seeding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    target = workspace.root / "SOUL.md"
    original_open = Path.open

    def open_with_concurrent_writer(
        path: Path, mode: Literal["r", "x"] = "r", *, encoding: str | None = None
    ) -> IO[str]:
        if path == target and mode == "x":
            with original_open(target, "w", encoding="utf-8") as concurrent_file:
                concurrent_file.write("Concurrent edit")
        return original_open(path, mode, encoding=encoding)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_with_concurrent_writer)
        assert workspace.ensure_initialized() == Ok(None)

    assert target.read_text(encoding="utf-8") == "Concurrent edit"
    assert (workspace.root / "USER.md").read_text(encoding="utf-8") == DEFAULT_USER_MD


def test_read_standing_reports_resolution_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _initialized(tmp_path)
    original_resolve = Path.resolve

    def resolve_with_inaccessible_file(path: Path, *, strict: bool = False) -> Path:
        if path.name == "SOUL.md":
            raise PermissionError("Memory filesystem unavailable")
        return original_resolve(path, strict=strict)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", resolve_with_inaccessible_file)
        result = workspace.read_standing()

    assert_err(
        result,
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot resolve memory file SOUL.md: Memory filesystem unavailable",
    )


def test_read_standing_returns_soul_and_summary(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = tmp_path / "data" / "memory"
    _write(root, "SOUL.md", "  Speak gently.  \n")
    _write(root, "USER.md", "# USER\n\n- likes tea\n")
    _write(root, "MEMORY.md", "# MEMORY\n\n## Facts\n\n- works remotely\n")
    standing = workspace.read_standing()

    assert isinstance(standing, Ok)
    assert standing.value.soul_md == "  Speak gently.  \n"
    assert standing.value.user_md == "# USER\n\n- likes tea\n"
    assert standing.value.memory_md == "# MEMORY\n\n## Facts\n\n- works remotely\n"
    defaults = _initialized(tmp_path / "fresh").read_standing()
    assert isinstance(defaults, Ok)
    assert defaults.value.soul_md == DEFAULT_SOUL_MD
    assert defaults.value.user_md == DEFAULT_USER_MD

    _write(root, "SOUL.md", "")
    empty_soul = workspace.read_standing()
    assert isinstance(empty_soul, Ok)
    assert empty_soul.value.soul_md == ""


def test_read_standing_recreates_missing_markdown(tmp_path: Path) -> None:
    workspace = _initialized(tmp_path)
    root = workspace.root
    (root / "SOUL.md").unlink()
    (root / "USER.md").unlink()
    (root / "MEMORY.md").unlink()

    standing = workspace.read_standing()

    assert isinstance(standing, Ok)
    assert standing.value.soul_md == DEFAULT_SOUL_MD
    assert standing.value.user_md == DEFAULT_USER_MD
    assert standing.value.memory_md == DEFAULT_MEMORY_MD
    assert (root / "SOUL.md").read_text(encoding="utf-8") == DEFAULT_SOUL_MD
    assert (root / "USER.md").read_text(encoding="utf-8") == DEFAULT_USER_MD
    assert (root / "MEMORY.md").read_text(encoding="utf-8") == DEFAULT_MEMORY_MD


def test_read_standing_allows_external_symlink_and_rejects_unreadable_files(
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
    standing = workspace.read_standing()
    assert isinstance(standing, Ok)
    assert standing.value.soul_md == "# Outside\n"

    (root / "SOUL.md").unlink()
    (root / "SOUL.md").write_text(DEFAULT_SOUL_MD, encoding="utf-8")
    (root / "USER.md").unlink()
    (root / "USER.md").mkdir()
    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file USER.md",
    )

    (root / "USER.md").rmdir()
    _write(root, "USER.md", DEFAULT_USER_MD)
    (root / "MEMORY.md").write_bytes(b"\xff")
    assert_err(
        workspace.read_standing(),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file MEMORY.md",
    )
