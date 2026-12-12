"""Plain Markdown vault: free-form read/write under a root directory.

There is no schema enforcement, no role model, no git automation and no
frontmatter parsing here. Notes are just Markdown files on disk.
"""

from pathlib import Path

MEMORY_INDEX_NAME = "MEMORY.md"

__all__ = ["MEMORY_INDEX_NAME", "Vault"]


class Vault:
    """A directory of Markdown notes, addressed by relative paths."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def ensure_initialized(self) -> Path:
        """Create the root directory if needed and return it."""
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root

    def read_memory_index(self) -> str:
        """Return the contents of ``MEMORY.md``, or ``""`` when absent."""
        path = self._root / MEMORY_INDEX_NAME
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def write_memory_index(self, content: str) -> Path:
        """Write ``content`` to ``MEMORY.md`` and return its path."""
        path = self._root / MEMORY_INDEX_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_note(self, rel_path: str | Path) -> str:
        """Read a note. Raises ``FileNotFoundError`` when it does not exist."""
        path = self._resolve(rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"note not found: {rel_path}")
        return path.read_text(encoding="utf-8")

    def write_note(self, rel_path: str | Path, content: str) -> Path:
        """Write a note, creating parent directories. Overwrites existing files."""
        path = self._resolve(rel_path)
        if path == self._root:
            raise ValueError("note path must not be the vault root")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def delete_note(self, rel_path: str | Path) -> None:
        """Delete a note if it exists; do nothing otherwise."""
        path = self._resolve(rel_path)
        path.unlink(missing_ok=True)

    def list_notes(self, subdir: str = "") -> list[Path]:
        """List ``.md`` notes under ``subdir`` as sorted root-relative paths."""
        base = self._root if not subdir else self._resolve(subdir)
        if not base.is_dir():
            return []
        return sorted(
            (p.relative_to(self._root) for p in base.rglob("*.md") if p.is_file()),
            key=lambda p: p.as_posix(),
        )

    def _resolve(self, rel_path: str | Path) -> Path:
        """Map a vault-relative path onto the filesystem (symlinks allowed)."""
        candidate = Path(rel_path)
        if candidate.is_absolute():
            return candidate
        return self._root / candidate
