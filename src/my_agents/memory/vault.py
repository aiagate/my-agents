"""Plain Markdown vault: notes under a fixed directory layout.

There is no schema enforcement and no git automation. Notes stay plain
Markdown files on disk. Reads accept whatever is already there; writes are
bounded to the areas an agent may touch, while the long-term memory notes and
the index belong to the consolidation batch.
"""

import os
import stat
import tempfile
from enum import StrEnum
from pathlib import Path

MEMORY_INDEX_NAME = "MEMORY.md"
INBOX_DIR = "00_inbox"
HANDOFF_DIR = "01_handoffs"
MEMORY_DIR = "10_memory"
ARCHIVE_DIR = "99_archive"
MEMORY_SUBDIRS = ("decisions", "rules", "mistakes", "daily", "people", "groups")
LAYOUT_DIRS = (
    INBOX_DIR,
    HANDOFF_DIR,
    MEMORY_DIR,
    *(f"{MEMORY_DIR}/{name}" for name in MEMORY_SUBDIRS),
    ARCHIVE_DIR,
)

_FOREGROUND_NOTES = ("SOUL.md", "IDENTITY.md", "AGENTS.md", "USER.md", MEMORY_INDEX_NAME)
# MEMORY.md remains owned by consolidation.
_PROMPT_TEMPLATES = {
    "SOUL.md": "# Personality\n\n## Values\n\n## Tone\n",
    "IDENTITY.md": "# Identity\n\n## Name\n\n## Character\n",
    "USER.md": "# User\n\n## Preferred name\n\n## Time zone\n\n## Preferences\n",
    "AGENTS.md": "# Working conventions\n",
    "TOOLS.md": "# Local tool notes\n",
    "PROACTIVE_PREFERENCES.md": (
        "# Proactive preferences\n\n## Tell me about\n\n## Never tell me about\n\n## When\n\n## How\n"
    ),
}

_SESSION_WRITE_DIRS = (INBOX_DIR, HANDOFF_DIR)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

__all__ = [
    "ARCHIVE_DIR",
    "HANDOFF_DIR",
    "INBOX_DIR",
    "LAYOUT_DIRS",
    "MEMORY_DIR",
    "MEMORY_INDEX_NAME",
    "MEMORY_SUBDIRS",
    "Vault",
    "VaultRole",
    "prompt_note_names",
    "prompt_note_title",
]


def prompt_note_title(name: str) -> str:
    if name == MEMORY_INDEX_NAME:
        return "Long-Term Memory Index"
    return _PROMPT_TEMPLATES[name].splitlines()[0].removeprefix("# ")


def prompt_note_names(*, foreground: bool, proactive: bool = False) -> tuple[str, ...]:
    if not foreground:
        return ("AGENTS.md", "TOOLS.md")
    return (*_FOREGROUND_NOTES, "PROACTIVE_PREFERENCES.md") if proactive else _FOREGROUND_NOTES


class VaultRole(StrEnum):
    SESSION = "session"
    CONSOLIDATION = "consolidation"


class Vault:
    """A directory of Markdown notes, addressed by relative paths."""

    def __init__(self, root: Path | str, role: VaultRole | str = VaultRole.SESSION) -> None:
        # Keep the configured path as-is so ``root`` stays comparable; all
        # containment checks work on resolved paths.
        self._root = Path(root).expanduser()
        self._role = VaultRole(role)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def role(self) -> VaultRole:
        return self._role

    def ensure_initialized(self, *, create_prompt_notes: bool = False) -> Path:
        """Initialize the layout, optionally adding editable templates on application startup."""
        self._root.mkdir(parents=True, exist_ok=True)
        for name in LAYOUT_DIRS:
            directory = self._root / name
            if directory.is_symlink():
                raise ValueError(f"symbolic links are not allowed in the vault: {name}")
            directory.mkdir(parents=True, exist_ok=True)
        if create_prompt_notes:
            for name, template in _PROMPT_TEMPLATES.items():
                path = self._root / name
                try:
                    self._create_new(path, template)
                except FileExistsError:
                    self._require_regular_file(path)
        return self._root

    def read_prompt_notes(self, *, foreground: bool, proactive: bool = False) -> dict[str, str]:
        notes = {}
        for name in prompt_note_names(foreground=foreground, proactive=proactive):
            try:
                content = self.read_note(name)
            except FileNotFoundError:
                continue
            if content.strip() and content.split() != _PROMPT_TEMPLATES.get(name, "").split():
                notes[name] = content
        return notes

    def read_memory_index(self) -> str:
        """Return ``MEMORY.md``, or ``""`` when it does not exist yet."""
        path = self._root / MEMORY_INDEX_NAME
        if not path.exists() and not path.is_symlink():
            return ""
        return self._read_file(path)

    def write_memory_index(self, content: str) -> Path:
        """Replace ``MEMORY.md`` atomically. Consolidation only."""
        self._require_role("write the memory index")
        return self._atomic_write(self._root / MEMORY_INDEX_NAME, content)

    def read_note(self, rel_path: str | Path) -> str:
        """Read a note. Raises ``FileNotFoundError`` when it does not exist."""
        return self._read_file(self._resolve(rel_path))

    def write_note(self, rel_path: str | Path, content: str) -> Path:
        """Write a note in an agent-writable area, replacing it atomically."""
        path = self._resolve(rel_path)
        if path == self._root:
            raise ValueError("note path must not be the vault root")
        if (
            self._role is VaultRole.SESSION
            and path != self._root / "USER.md"
            and self._top_area(path) not in _SESSION_WRITE_DIRS
        ):
            raise PermissionError(f"session writes are limited to {', '.join(_SESSION_WRITE_DIRS)}, USER.md")
        return self._atomic_write(path, content)

    def create_memory_note(self, rel_path: str | Path, content: str) -> Path:
        """Create a new long-term note without overwriting one. Consolidation only."""
        self._require_role("create memory notes")
        path = self._resolve(rel_path)
        if self._top_area(path) != MEMORY_DIR:
            raise ValueError(f"memory notes must live under {MEMORY_DIR}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return self._create_new(path, content)

    def archive_note(self, rel_path: str | Path) -> Path:
        """Move a top-level ``00_inbox`` note to the archive. Consolidation only."""
        self._require_role("archive inbox notes")
        path = self._resolve(rel_path)
        if path.parent != self._root / INBOX_DIR or self._top_area(path) != INBOX_DIR:
            raise ValueError(f"only notes directly in {INBOX_DIR} can be archived")
        self._require_regular_file(path)
        archive = self._root / ARCHIVE_DIR
        if archive.is_symlink():
            raise ValueError("symbolic links are not allowed in the vault")
        archive.mkdir(parents=True, exist_ok=True)
        destination = archive / path.name
        index = 1
        while destination.exists() or destination.is_symlink():
            index += 1
            destination = archive / f"{path.stem}-{index}{path.suffix}"
            if index > 9999:
                raise FileExistsError(f"no free archive name for {path.name}")
        os.replace(path, destination)
        return destination

    def delete_note(self, rel_path: str | Path) -> None:
        """Delete a note from an agent-writable area if it exists."""
        path = self._resolve(rel_path)
        if self._role is VaultRole.SESSION and self._top_area(path) not in _SESSION_WRITE_DIRS:
            raise PermissionError(f"session deletes are limited to {', '.join(_SESSION_WRITE_DIRS)}")
        path.unlink(missing_ok=True)

    def list_notes(self, subdir: str = "") -> list[Path]:
        """List ``.md`` notes under ``subdir`` as sorted root-relative paths."""
        base = self._root if not subdir else self._resolve(subdir)
        if not base.is_dir():
            return []
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(name for name in dirnames if not current.joinpath(name).is_symlink())
            files.extend(
                current / name for name in filenames if name.endswith(".md") and not current.joinpath(name).is_symlink()
            )
        return sorted((path.relative_to(self._root) for path in files), key=lambda path: path.as_posix())

    def _require_role(self, action: str) -> None:
        if self._role is not VaultRole.CONSOLIDATION:
            raise PermissionError(f"{action} requires the consolidation role")

    def _top_area(self, path: Path) -> str:
        relative = path.relative_to(self._root)
        return relative.parts[0] if relative.parts else ""

    def _resolved_root(self) -> Path:
        return self._root.resolve()

    def _resolve(self, rel_path: str | Path) -> Path:
        """Map a vault-relative path, rejecting absolute paths, escapes and links."""
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError("note path must be vault-relative")
        current = self._root
        for part in candidate.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError("note path escapes the vault root")
            current = current / part
            if current.is_symlink():
                raise ValueError("symbolic links are not allowed in the vault")
        root = self._resolved_root()
        resolved = (self._root / candidate).resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("note path escapes the vault root")
        return self._root / candidate

    def _read_file(self, path: Path) -> str:
        self._require_regular_file(path)
        try:
            fd = os.open(path, os.O_RDONLY | _NOFOLLOW)
        except FileNotFoundError:
            raise FileNotFoundError(f"note not found: {path.name}") from None
        try:
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                return handle.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path.name} is not UTF-8 text") from exc

    def _require_regular_file(self, path: Path) -> None:
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"note not found: {path.name}") from None
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("symbolic links are not allowed in the vault")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path.name} is not a regular file")

    def _atomic_write(self, path: Path, content: str) -> Path:
        if path.is_symlink():
            raise ValueError("symbolic links are not allowed in the vault")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_name = self._stage(path, content)
        try:
            os.replace(temp_name, path)
        except OSError:
            Path(temp_name).unlink(missing_ok=True)
            raise
        return path

    def _create_new(self, path: Path, content: str) -> Path:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"note already exists: {path.name}")
        temp_name = self._stage(path, content)
        try:
            # A hard link publishes the finished file, so a reader never sees
            # a partial note and an existing note is never replaced.
            os.link(temp_name, path)
        except FileExistsError:
            raise FileExistsError(f"note already exists: {path.name}") from None
        finally:
            Path(temp_name).unlink(missing_ok=True)
        return path

    def _stage(self, path: Path, content: str) -> str:
        try:
            fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".md")
        except OSError as exc:
            raise OSError(f"cannot stage {path.name}: {exc}") from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_name, 0o644)
        except (OSError, UnicodeEncodeError):
            Path(temp_name).unlink(missing_ok=True)
            raise
        return temp_name
