import fcntl
import os
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from flow_res import Err, Ok, Result, is_err

from my_agents.core.memory import (
    DEFAULT_MEMORY_MD,
    DEFAULT_SOUL_MD,
    DEFAULT_USER_MD,
    normalize_memory_rel_path,
    parse_soul,
)
from my_agents.core.types import AppError, AppErrorKind, StandingMemory

_MAX_GREP_BYTES = 16 * 1024
_MAX_READ_LINES = 200
_MAX_READ_BYTES = 16 * 1024
_OPTIONAL_STANDING_FILES = (
    "USER.md",
    "MEMORY.md",
    "PROACTIVE_PREFERENCES.md",
)


def _validation(message: str) -> AppError:
    return AppError(AppErrorKind.VALIDATION, message)


def _not_found(message: str) -> AppError:
    return AppError(AppErrorKind.NOT_FOUND, message)


def _storage(message: str) -> AppError:
    return AppError(AppErrorKind.STORAGE, message)


def _validate_prefix(prefix: str) -> Result[str, AppError]:
    segments = [segment for segment in prefix.split("/") if segment]
    if (
        "\\" in prefix
        or prefix.startswith("/")
        or any(ord(char) < 32 or ord(char) == 127 for char in prefix)
        or any(
            segment in {".", ".."} or segment.startswith(".") for segment in segments
        )
    ):
        return Err(_validation("Memory path prefix is invalid."))
    return Ok(prefix)


def _read_text(path: Path, rel_path: str) -> Result[str, AppError]:
    try:
        return Ok(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        return Err(_storage(f"Cannot read memory file {rel_path}: {exc}"))


def _write_atomic(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except OSError, UnicodeError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


class MemoryWorkspace:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._lock_path = root.parent / ".memory.lock"
        self._blocked: AppError | None = None

    def block_reads(self, error: AppError) -> None:
        self._blocked = error

    def clear_block(self) -> None:
        self._blocked = None

    @property
    def blocked_error(self) -> AppError | None:
        return self._blocked

    def _integrity_error(self) -> AppError | None:
        return self._blocked

    @contextmanager
    def _lock(self) -> Generator[None]:
        self._root.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(self._lock_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except BaseException:
            os.close(handle)
            raise
        try:
            yield
        finally:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                os.close(handle)

    def _resolve(self, rel_path: str) -> Result[Path, AppError]:
        normalized = normalize_memory_rel_path(rel_path)
        if is_err(normalized):
            return Err(normalized.error)
        root = self._root.resolve()
        resolved = (root / normalized.value).resolve(strict=False)
        if not resolved.is_relative_to(root):
            return Err(
                _validation(
                    f"Memory path escapes the memory directory: {normalized.value}"
                )
            )
        return Ok(resolved)

    def _read(self, rel_path: str) -> Result[str, AppError]:
        blocked = self._integrity_error()
        if blocked is not None:
            return Err(blocked)
        resolved = self._resolve(rel_path)
        if is_err(resolved):
            return Err(resolved.error)
        if not resolved.value.exists():
            return Err(_not_found(f"Memory file not found: {rel_path}"))
        return _read_text(resolved.value, rel_path)

    def ensure_initialized(self) -> Result[None, AppError]:
        try:
            self._root.parent.mkdir(parents=True, exist_ok=True)
            with self._lock():
                if self._root.exists():
                    return Ok(None)
                self._root.mkdir()
                (self._root / "daily").mkdir()
                (self._root / "notes").mkdir()
                _write_atomic(self._root / "SOUL.md", DEFAULT_SOUL_MD)
                _write_atomic(self._root / "USER.md", DEFAULT_USER_MD)
                _write_atomic(self._root / "MEMORY.md", DEFAULT_MEMORY_MD)
        except (OSError, UnicodeError) as exc:
            return Err(_storage(f"Cannot initialize memory directory: {exc}"))
        return Ok(None)

    def read_standing(self) -> Result[StandingMemory, AppError]:
        soul_text = self._read("SOUL.md")
        if is_err(soul_text):
            return Err(soul_text.error)
        soul = parse_soul(soul_text.value)
        if is_err(soul):
            return Err(soul.error)
        optional: list[str] = []
        for rel_path in _OPTIONAL_STANDING_FILES:
            text = self.read_optional(rel_path)
            if is_err(text):
                return Err(text.error)
            optional.append(text.value)
        return Ok(
            StandingMemory(
                soul=soul.value,
                user_md=optional[0],
                memory_md=optional[1],
                proactive_preferences_md=optional[2],
            )
        )

    def read_optional(self, rel_path: str) -> Result[str, AppError]:
        resolved = self._resolve(rel_path)
        if is_err(resolved):
            return Err(resolved.error)
        if not resolved.value.exists():
            return Ok("")
        return _read_text(resolved.value, rel_path)

    def read_snapshot(self, rel_path: str) -> Result[tuple[bool, str], AppError]:
        resolved = self._resolve(rel_path)
        if is_err(resolved):
            return Err(resolved.error)
        if not resolved.value.exists():
            return Ok((False, ""))
        text = _read_text(resolved.value, rel_path)
        if is_err(text):
            return Err(text.error)
        return Ok((True, text.value))

    def remove_files(self, rel_paths: Sequence[str]) -> Result[None, AppError]:
        targets: list[Path] = []
        root = self._root.resolve()
        for rel_path in rel_paths:
            resolved = self._resolve(rel_path)
            if is_err(resolved):
                return Err(resolved.error)
            if resolved.value.relative_to(root).as_posix().casefold() == "soul.md":
                return Err(_validation("SOUL.md is read-only."))
            targets.append(resolved.value)
        try:
            with self._lock():
                for path in targets:
                    path.unlink(missing_ok=True)
        except OSError as exc:
            return Err(_storage(f"Cannot remove memory file: {exc}"))
        return Ok(None)

    def write_files_atomic(
        self, updates: Sequence[tuple[str, str]]
    ) -> Result[None, AppError]:
        targets: list[tuple[Path, str]] = []
        root = self._root.resolve()
        for rel_path, content in updates:
            resolved = self._resolve(rel_path)
            if is_err(resolved):
                return Err(resolved.error)
            if resolved.value.relative_to(root).as_posix().casefold() == "soul.md":
                return Err(_validation("SOUL.md is read-only."))
            targets.append((resolved.value, content))
        try:
            with self._lock():
                for path, content in targets:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _write_atomic(path, content)
        except (OSError, UnicodeError) as exc:
            return Err(_storage(f"Cannot write memory file: {exc}"))
        return Ok(None)

    def iter_markdown_files(
        self,
    ) -> Result[tuple[tuple[str, Path, int, int], ...], AppError]:
        blocked = self._integrity_error()
        if blocked is not None:
            return Err(blocked)
        if not self._root.exists():
            return Ok(())
        root = self._root.resolve()
        found: list[tuple[str, Path, int, int]] = []
        for directory, dirnames, filenames in os.walk(self._root, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            for name in sorted(filenames):
                if name.startswith(".") or not name.endswith(".md"):
                    continue
                path = Path(directory) / name
                try:
                    if not path.resolve().is_relative_to(root):
                        return Err(
                            _validation(
                                "Memory file escapes the memory directory: "
                                f"{path.relative_to(self._root).as_posix()}"
                            )
                        )
                    stat = path.stat()
                except OSError as exc:
                    return Err(_storage(f"Cannot read memory file metadata: {exc}"))
                found.append(
                    (
                        path.relative_to(self._root).as_posix(),
                        path,
                        stat.st_mtime_ns,
                        stat.st_size,
                    )
                )
        return Ok(tuple(sorted(found)))

    def list_files(
        self, prefix: str = ""
    ) -> Result[tuple[tuple[str, int, tuple[str, ...]], ...], AppError]:
        validated = _validate_prefix(prefix)
        if is_err(validated):
            return Err(validated.error)
        listed = self.iter_markdown_files()
        if is_err(listed):
            return Err(listed.error)
        files: list[tuple[str, int, tuple[str, ...]]] = []
        for rel_path, path, _mtime_ns, size_bytes in listed.value:
            if not rel_path.startswith(validated.value):
                continue
            text = _read_text(path, rel_path)
            if is_err(text):
                return Err(text.error)
            headings = tuple(
                line[3:].strip()
                for line in text.value.splitlines()
                if line.startswith("## ")
            )
            files.append((rel_path, size_bytes, headings))
        return Ok(tuple(files))

    def grep(
        self,
        pattern: str,
        *,
        path_prefix: str = "",
        context_lines: int = 2,
        limit: int = 20,
    ) -> Result[tuple[str, ...], AppError]:
        if not pattern.strip():
            return Err(_validation("Search pattern is empty."))
        if context_lines < 0:
            return Err(_validation("context_lines must be non-negative."))
        if limit <= 0:
            return Err(_validation("limit must be positive."))
        validated = _validate_prefix(path_prefix)
        if is_err(validated):
            return Err(validated.error)
        listed = self.iter_markdown_files()
        if is_err(listed):
            return Err(listed.error)
        needle = pattern.casefold()
        blocks: list[str] = []
        used_bytes = 0
        for rel_path, path, _mtime_ns, _size_bytes in listed.value:
            if not rel_path.startswith(validated.value):
                continue
            text = _read_text(path, rel_path)
            if is_err(text):
                return Err(text.error)
            lines = text.value.splitlines()
            for number, line in enumerate(lines, start=1):
                if needle not in line.casefold():
                    continue
                start = max(1, number - context_lines)
                end = min(len(lines), number + context_lines)
                block = "\n".join(
                    f"{rel_path}:L{index}: {lines[index - 1]}"
                    for index in range(start, end + 1)
                )
                block_bytes = len(block.encode("utf-8"))
                if used_bytes + block_bytes > _MAX_GREP_BYTES:
                    return Ok(tuple(blocks))
                blocks.append(block)
                used_bytes += block_bytes
                if len(blocks) >= limit:
                    return Ok(tuple(blocks))
        return Ok(tuple(blocks))

    def read_lines(
        self, rel_path: str, *, start_line: int = 1, end_line: int = 120
    ) -> Result[str, AppError]:
        if start_line < 1:
            return Err(_validation("start_line must be at least 1."))
        if end_line < start_line:
            return Err(_validation("end_line must be at least start_line."))
        text = self._read(rel_path)
        if is_err(text):
            return Err(text.error)
        lines = text.value.splitlines()
        last_line = min(end_line, start_line + _MAX_READ_LINES - 1, len(lines))
        rendered: list[str] = []
        used_bytes = 0
        for number in range(start_line, last_line + 1):
            line = f"L{number}: {lines[number - 1]}"
            line_bytes = len(line.encode("utf-8"))
            if used_bytes + line_bytes > _MAX_READ_BYTES:
                break
            rendered.append(line)
            used_bytes += line_bytes + 1
        return Ok("\n".join(rendered))
