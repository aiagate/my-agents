"""Obsidian vault initializer and permission-bounded note adapter."""

import os
import re
import stat
import subprocess
import tempfile
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

from my_agents.memory.frontmatter import (
    NoteDocument,
    NoteType,
    parse_note,
    render_note,
)
from my_agents.result import AppError, Err, Ok, Result

MAX_HANDOFF_LINES = 40

_MEMORY_HEADER = "# Memory\n\n"
_VAULT_DIRS = (
    "00_inbox",
    "01_handoffs",
    "10_memory/decisions",
    "10_memory/rules",
    "10_memory/mistakes",
    "90_templates",
    "99_archive",
)
_RESERVED_PATHS = (
    "00_inbox",
    "01_handoffs",
    "10_memory",
    "10_memory/decisions",
    "10_memory/rules",
    "10_memory/mistakes",
    "90_templates",
    "99_archive",
    "MEMORY.md",
)
_MEMORY_SUBDIRS = frozenset({"decisions", "rules", "mistakes"})
_TYPE_SUBDIRS: dict[NoteType, str] = {
    "user": "decisions",
    "decision": "decisions",
    "rule": "rules",
    "mistake": "mistakes",
    "project": "decisions",
    "reference": "decisions",
}
_INIT_COMMIT_PATHS = (
    "MEMORY.md",
    "90_templates/note_template.md",
    "90_templates/handoff_template.md",
)
_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_-]+(?:\.md)?$")

_NOTE_TEMPLATE = """---
id: "YYYY-MM-DD-slug"
type: rule
area: "domain-name"
status: active
created: "YYYY-MM-DD"
replaced_by: ""
source: "daily-batch"
---
# 1行のタイトル（事実・ルール）

## Why
なぜこのルール・事実が存在するのか。

## How to apply
具体的にどの場面でどう適用するか。
"""

_HANDOFF_TEMPLATE = """# Handoff: YYYY-MM-DD HH:MM

## Done
- 

## Next
- 

## Notes
- 40行以内で書くこと。
"""


class VaultRole(StrEnum):
    SESSION = "session"
    CONSOLIDATION = "consolidation"


def _error(code: str, message: str, detail: object = "") -> AppError:
    return AppError(code, message, str(detail) if detail else "")


def _verify_reserved_components(
    root: Path, relative: str = ""
) -> Result[None, AppError]:
    """Reject a vault root or reserved path reached through a symlink."""
    current = root
    if current.is_symlink():
        return Err(_error("invalid_path", "vault root must not be a symlink"))
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            return Err(
                _error(
                    "invalid_path",
                    "symbolic links are not allowed in the vault layout",
                )
            )
    return Ok(None)


def _verify_layout(root: Path) -> Result[None, AppError]:
    checked = _verify_reserved_components(root)
    if isinstance(checked, Err):
        return checked
    for name in _RESERVED_PATHS:
        checked = _verify_reserved_components(root, name)
        if isinstance(checked, Err):
            return checked
    return Ok(None)


def _iter_markdown(base: Path) -> list[Path]:
    """Walk markdown files without following directory symlinks."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name for name in dirnames if not current.joinpath(name).is_symlink()
        )
        files.extend(
            current / name for name in sorted(filenames) if name.endswith(".md")
        )
    return files


def _create_if_missing(path: Path, text: str) -> Result[bool, AppError]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError:
        return Ok(False)
    except OSError as exc:
        return Err(_error("vault_init_failed", f"cannot create {path.name}", exc))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as exc:
        return Err(_error("vault_init_failed", f"cannot write {path.name}", exc))
    return Ok(True)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        check=False,
    )


def _init_git(root: Path) -> Result[None, AppError]:
    try:
        if root.joinpath(".git").exists():
            return Ok(None)
        initialized = _git(root, "init", "-q")
        if initialized.returncode != 0:
            return Err(
                _error("vault_git_failed", "git init failed", initialized.stderr)
            )
        # A fresh repository has no identity; keep the fallback local only.
        if _git(root, "config", "user.email").returncode != 0:
            _git(root, "config", "user.email", "my-agents@localhost")
        if _git(root, "config", "user.name").returncode != 0:
            _git(root, "config", "user.name", "my-agents")
        paths = [
            name
            for name in _INIT_COMMIT_PATHS
            if (root / name).is_file() and not (root / name).is_symlink()
        ]
        if not paths:
            return Ok(None)
        added = _git(root, "add", "--", *paths)
        if added.returncode != 0:
            return Err(_error("vault_git_failed", "git add failed", added.stderr))
        staged = _git(root, "diff", "--cached", "--quiet")
        if staged.returncode == 0:
            return Ok(None)
        committed = _git(root, "commit", "-q", "-m", "Initialize vault")
        if committed.returncode != 0:
            return Err(
                _error("vault_git_failed", "git commit failed", committed.stderr)
            )
        return Ok(None)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Err(_error("vault_git_failed", "git is unavailable", exc))


def init_vault(vault_path: Path) -> Result[Path, AppError]:
    root = vault_path.expanduser()
    checked = _verify_layout(root)
    if isinstance(checked, Err):
        return checked
    try:
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        checked = _verify_layout(root)
        if isinstance(checked, Err):
            return checked
        for name in _VAULT_DIRS:
            root.joinpath(name).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return Err(_error("vault_init_failed", "cannot create vault layout", exc))

    for name, text in (
        ("90_templates/note_template.md", _NOTE_TEMPLATE),
        ("90_templates/handoff_template.md", _HANDOFF_TEMPLATE),
    ):
        created = _create_if_missing(root / name, text)
        if isinstance(created, Err):
            return created

    # An existing vault whose index was lost recovers its rules from 10_memory.
    index = root / "MEMORY.md"
    if not index.exists() and not index.is_symlink():
        if _iter_markdown(root / "10_memory"):
            regenerated = VaultAdapter(
                root, VaultRole.CONSOLIDATION
            ).regenerate_memory_index()
            if isinstance(regenerated, Err):
                return regenerated
        else:
            created = _create_if_missing(index, _MEMORY_HEADER)
            if isinstance(created, Err):
                return created

    git = _init_git(root)
    if isinstance(git, Err):
        return git
    return Ok(root)


class VaultAdapter:
    def __init__(self, vault_path: Path, role: VaultRole) -> None:
        # Keep the raw path: resolve() would hide a vault root that is itself a link.
        self._raw_root = vault_path.expanduser()
        self._root = self._raw_root.resolve()
        self._role = role

    @property
    def root(self) -> Path:
        return self._root

    @property
    def role(self) -> VaultRole:
        return self._role

    def _verified_layout(self) -> Err[AppError] | None:
        if self._raw_root.is_symlink():
            return Err(_error("invalid_path", "vault root must not be a symlink"))
        checked = _verify_layout(self._root)
        return checked if isinstance(checked, Err) else None

    def _permission(self, method: str) -> Err[AppError] | None:
        if self._role != VaultRole.CONSOLIDATION:
            return Err(
                _error(
                    "permission_denied",
                    f"{method} requires the consolidation role",
                )
            )
        return None

    def _inside(self, *parts: str) -> Result[Path, AppError]:
        return self._ensure_inside(self._root.joinpath(*parts))

    def _ensure_inside(self, path: Path) -> Result[Path, AppError]:
        try:
            resolved = path.resolve()
        except OSError as exc:
            return Err(_error("invalid_path", "cannot resolve path", exc))
        if resolved == self._root or not resolved.is_relative_to(self._root):
            return Err(_error("invalid_path", "path escapes the vault root"))
        return Ok(path)

    def _ensure_under(self, base: Path, path: Path) -> Result[Path, AppError]:
        try:
            resolved_base = base.resolve()
            resolved = path.resolve()
        except OSError as exc:
            return Err(_error("invalid_path", "cannot resolve path", exc))
        if resolved == resolved_base or not resolved.is_relative_to(resolved_base):
            return Err(_error("invalid_path", "path escapes the reserved vault area"))
        return Ok(path)

    def _read_regular_file(self, path: Path) -> Result[str, AppError]:
        contained = self._ensure_inside(path)
        if isinstance(contained, Err):
            return contained
        try:
            # Check before open: opening a FIFO could block.
            info = os.lstat(path)
        except FileNotFoundError:
            return Err(_error("not_found", f"{path.name} does not exist"))
        except OSError as exc:
            return Err(_error("invalid_path", f"cannot inspect {path.name}", exc))
        if stat.S_ISLNK(info.st_mode):
            return Err(_error("invalid_path", "symbolic links are not allowed"))
        if not stat.S_ISREG(info.st_mode):
            return Err(_error("invalid_path", f"{path.name} is not a regular file"))
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return Err(_error("not_found", f"{path.name} does not exist"))
        except OSError as exc:
            return Err(_error("vault_io_failed", f"cannot open {path.name}", exc))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return Err(_error("invalid_path", f"{path.name} is not a regular file"))
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                return Ok(handle.read())
        except (OSError, UnicodeDecodeError) as exc:
            return Err(_error("vault_io_failed", f"cannot read {path.name}", exc))

    def _write_new(self, path: Path, text: str) -> Result[Path, AppError]:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags, 0o644)
        except FileExistsError:
            return Err(_error("already_exists", f"{path.name} already exists"))
        except OSError as exc:
            return Err(_error("vault_io_failed", f"cannot create {path.name}", exc))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as exc:
            return Err(_error("vault_io_failed", f"cannot write {path.name}", exc))
        return Ok(path)

    def _atomic_write(self, path: Path, text: str) -> Result[Path, AppError]:
        contained = self._ensure_inside(path)
        if isinstance(contained, Err):
            return contained
        if path.is_symlink():
            return Err(_error("invalid_path", "symbolic links are not allowed"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                dir=path.parent, prefix=".tmp-", suffix=".md"
            )
        except OSError as exc:
            return Err(_error("vault_io_failed", f"cannot stage {path.name}", exc))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_name, 0o644)
            os.replace(temp_name, path)
        except OSError as exc:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            return Err(_error("vault_io_failed", f"cannot save {path.name}", exc))
        return Ok(path)

    def _load_notes(
        self, files: list[Path], status: str
    ) -> Result[list[NoteDocument], AppError]:
        notes: list[NoteDocument] = []
        for path in files:
            text = self._read_regular_file(path)
            if isinstance(text, Err):
                return text
            note = parse_note(text.value, path)
            if isinstance(note, Err):
                return note
            if note.value.frontmatter.status == status:
                notes.append(note.value)
        notes.sort(key=lambda note: (note.frontmatter.id, str(note.path)))
        return Ok(notes)

    # Read operations: available to both roles.

    def read_memory_index(self) -> Result[str, AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        index = self._inside("MEMORY.md")
        if isinstance(index, Err):
            return index
        if not index.value.exists() and not index.value.is_symlink():
            return Err(_error("memory_index_missing", "MEMORY.md is missing"))
        return self._read_regular_file(index.value)

    def list_unmerged_inbox(self) -> Result[list[NoteDocument], AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        inbox = self._inside("00_inbox")
        if isinstance(inbox, Err):
            return inbox
        try:
            files = sorted(inbox.value.glob("*.md"))
        except OSError as exc:
            return Err(_error("vault_io_failed", "cannot list inbox", exc))
        return self._load_notes(files, "unmerged")

    def list_active_memories(self) -> Result[list[NoteDocument], AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        memory = self._inside("10_memory")
        if isinstance(memory, Err):
            return memory
        return self._load_notes(_iter_markdown(memory.value), "active")

    def list_all_memory_ids(self) -> Result[set[str], AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        memory = self._inside("10_memory")
        if isinstance(memory, Err):
            return memory
        ids: set[str] = set()
        for path in _iter_markdown(memory.value):
            text = self._read_regular_file(path)
            if isinstance(text, Err):
                return text
            note = parse_note(text.value, path)
            if isinstance(note, Err):
                return note
            ids.add(note.value.frontmatter.id)
        return Ok(ids)

    # Bounded writes: available to both roles.

    def append_inbox(self, slug: str, note: NoteDocument) -> Result[Path, AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        if not _SLUG_RE.fullmatch(slug):
            return Err(_error("invalid_path", "slug must match [a-zA-Z0-9_-]+"))
        if note.frontmatter.status != "unmerged":
            return Err(_error("invalid_note", "inbox notes must be unmerged"))
        path = self._inside("00_inbox", f"{slug}.md")
        if isinstance(path, Err):
            return path
        bounded = self._ensure_under(self._root / "00_inbox", path.value)
        if isinstance(bounded, Err):
            return bounded
        path.value.parent.mkdir(parents=True, exist_ok=True)
        return self._write_new(path.value, render_note(note))

    def write_handoff(self, filename: str, content: str) -> Result[Path, AppError]:
        checked = self._verified_layout()
        if checked is not None:
            return checked
        if not _FILENAME_RE.fullmatch(filename):
            return Err(
                _error("invalid_path", "filename must match [a-zA-Z0-9_-]+(.md)?")
            )
        if len(content.splitlines()) > MAX_HANDOFF_LINES:
            return Err(
                _error(
                    "handoff_too_long",
                    f"handoff must be at most {MAX_HANDOFF_LINES} lines",
                )
            )
        path = self._inside("01_handoffs", filename)
        if isinstance(path, Err):
            return path
        bounded = self._ensure_under(self._root / "01_handoffs", path.value)
        if isinstance(bounded, Err):
            return bounded
        return self._atomic_write(path.value, content)

    # Batch-only operations: consolidation role required.

    def promote_memory(
        self, note: NoteDocument, subdir: str | None = None
    ) -> Result[Path, AppError]:
        denied = self._permission("promote_memory")
        if denied is not None:
            return denied
        checked = self._verified_layout()
        if checked is not None:
            return checked
        if note.frontmatter.status != "active":
            return Err(_error("invalid_note", "promoted memories must be active"))
        if subdir is None:
            subdir = _TYPE_SUBDIRS[note.frontmatter.type]
        if subdir not in _MEMORY_SUBDIRS:
            return Err(_error("invalid_path", "unsupported memory subdirectory"))
        if not _SLUG_RE.fullmatch(note.frontmatter.id):
            return Err(_error("invalid_path", "note id must be path-safe"))
        path = self._inside("10_memory", subdir, f"{note.frontmatter.id}.md")
        if isinstance(path, Err):
            return path
        bounded = self._ensure_under(self._root / "10_memory" / subdir, path.value)
        if isinstance(bounded, Err):
            return bounded
        path.value.parent.mkdir(parents=True, exist_ok=True)
        return self._write_new(path.value, render_note(note))

    def mark_replaced(
        self, note_id: str, replaced_by_id: str
    ) -> Result[Path, AppError]:
        denied = self._permission("mark_replaced")
        if denied is not None:
            return denied
        checked = self._verified_layout()
        if checked is not None:
            return checked
        active = self.list_active_memories()
        if isinstance(active, Err):
            return active
        for note in active.value:
            if note.frontmatter.id != note_id:
                continue
            if note.path is None:
                return Err(_error("vault_io_failed", "note has no path"))
            bounded = self._ensure_under(self._root / "10_memory", note.path)
            if isinstance(bounded, Err):
                return bounded
            updated = replace(
                note,
                frontmatter=replace(
                    note.frontmatter, status="replaced", replaced_by=replaced_by_id
                ),
            )
            return self._atomic_write(note.path, render_note(updated))
        return Err(_error("not_found", f"active note {note_id!r} was not found"))

    def regenerate_memory_index(self) -> Result[Path, AppError]:
        denied = self._permission("regenerate_memory_index")
        if denied is not None:
            return denied
        checked = self._verified_layout()
        if checked is not None:
            return checked
        active = self.list_active_memories()
        if isinstance(active, Err):
            return active
        lines = []
        for note in active.value:
            frontmatter = note.frontmatter
            relative = (
                note.path.relative_to(self._root).as_posix()
                if note.path is not None
                else ""
            )
            lines.append(
                f"- [{frontmatter.id}] ({frontmatter.type}/{frontmatter.area}) "
                f"{note.title or frontmatter.id} — `{relative}`"
            )
        content = _MEMORY_HEADER + "".join(f"{line}\n" for line in lines)
        index = self._inside("MEMORY.md")
        if isinstance(index, Err):
            return index
        return self._atomic_write(index.value, content)

    def archive_inbox_file(self, path: Path) -> Result[Path, AppError]:
        denied = self._permission("archive_inbox_file")
        if denied is not None:
            return denied
        checked = self._verified_layout()
        if checked is not None:
            return checked
        candidate = path.expanduser()
        candidate = candidate if candidate.is_absolute() else self._root / candidate
        contained = self._ensure_inside(candidate)
        if isinstance(contained, Err):
            return contained
        inbox = self._inside("00_inbox")
        archive = self._inside("99_archive")
        if isinstance(inbox, Err):
            return inbox
        if isinstance(archive, Err):
            return archive
        try:
            if candidate.parent.resolve() != inbox.value.resolve():
                return Err(_error("invalid_path", "path is not directly in 00_inbox"))
            info = os.lstat(candidate)
        except FileNotFoundError:
            return Err(_error("not_found", f"{candidate.name} does not exist"))
        except OSError as exc:
            return Err(_error("invalid_path", "cannot inspect inbox file", exc))
        if stat.S_ISLNK(info.st_mode):
            return Err(_error("invalid_path", "symbolic links are not allowed"))
        if not stat.S_ISREG(info.st_mode):
            return Err(_error("invalid_path", "not a regular file"))

        try:
            archive.value.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return Err(_error("vault_io_failed", "cannot create archive", exc))
        # shortcut: single-process vault access, so the free-name check is not locked.
        destination = archive.value / candidate.name
        index = 1
        while destination.exists() or destination.is_symlink():
            index += 1
            destination = archive.value / f"{candidate.stem}-{index}{candidate.suffix}"
            if index > 9999:
                return Err(_error("already_exists", "no free archive name"))
        bounded = self._ensure_under(archive.value, destination)
        if isinstance(bounded, Err):
            return bounded
        try:
            os.replace(candidate, destination)
        except OSError as exc:
            return Err(_error("vault_io_failed", "cannot archive inbox file", exc))
        return Ok(destination)
