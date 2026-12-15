"""Vault layout and permissions for already validated vault-relative paths."""

from enum import StrEnum
from pathlib import Path
from typing import Protocol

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


_SESSION_WRITE_DIRS = (INBOX_DIR, HANDOFF_DIR)


class VaultRole(StrEnum):
    SESSION = "session"
    CONSOLIDATION = "consolidation"

    def require_consolidation(self, action: str) -> None:
        if self is not VaultRole.CONSOLIDATION:
            raise PermissionError(f"{action} requires the consolidation role")

    def require_write(self, relative: Path) -> None:
        if self is VaultRole.SESSION and relative != Path("USER.md") and relative.parts[0] not in _SESSION_WRITE_DIRS:
            raise PermissionError(f"session writes are limited to {', '.join(_SESSION_WRITE_DIRS)}, USER.md")

    def require_delete(self, relative: Path) -> None:
        if self is VaultRole.SESSION and relative.parts[0] not in _SESSION_WRITE_DIRS:
            raise PermissionError(f"session deletes are limited to {', '.join(_SESSION_WRITE_DIRS)}")


class NoteStore(Protocol):
    @property
    def role(self) -> VaultRole: ...
    @property
    def root(self) -> Path: ...
    def list_notes(self, subdir: str = "") -> list[Path]: ...
    def read_note(self, rel_path: str | Path) -> str: ...
    def create_memory_note(self, rel_path: str | Path, content: str) -> Path: ...
    def archive_note(self, rel_path: str | Path) -> Path: ...
    def read_memory_index(self) -> str: ...
    def write_memory_index(self, content: str) -> Path: ...
