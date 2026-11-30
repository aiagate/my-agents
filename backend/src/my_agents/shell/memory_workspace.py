from pathlib import Path

from flow_res import Err, Ok, Result, is_err

from my_agents.core.memory import DEFAULT_MEMORY_MD, DEFAULT_SOUL_MD, DEFAULT_USER_MD
from my_agents.core.types import AppError, AppErrorKind, StandingMemory


def _storage(message: str) -> AppError:
    return AppError(AppErrorKind.STORAGE, message)


def _seed(path: Path, content: str) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        pass
    else:
        return
    try:
        handle = path.open("x", encoding="utf-8")
    except FileExistsError:
        return
    with handle:
        handle.write(content)


class MemoryWorkspace:
    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def _standing_path(self, rel_path: str) -> Result[Path, AppError]:
        try:
            root = self._root.resolve()
            path = (root / rel_path).resolve()
        except OSError as exc:
            return Err(_storage(f"Cannot resolve memory file {rel_path}: {exc}"))
        if not path.is_relative_to(root):
            return Err(
                AppError(
                    AppErrorKind.VALIDATION,
                    f"Memory path escapes the memory directory: {rel_path}",
                )
            )
        return Ok(path)

    def _read(self, rel_path: str, default: str) -> Result[str, AppError]:
        path = self._standing_path(rel_path)
        if is_err(path):
            return path
        try:
            try:
                return Ok(path.value.read_text(encoding="utf-8"))
            except FileNotFoundError:
                _seed(self._root / rel_path, default)
            return Ok(path.value.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            return Err(_storage(f"Cannot read memory file {rel_path}: {exc}"))

    def ensure_initialized(self) -> Result[None, AppError]:
        try:
            if not self._root.exists():
                self._root.mkdir(parents=True, exist_ok=True)
                (self._root / "daily").mkdir(exist_ok=True)
                (self._root / "notes").mkdir(exist_ok=True)
            _seed(self._root / "SOUL.md", DEFAULT_SOUL_MD)
            _seed(self._root / "USER.md", DEFAULT_USER_MD)
            _seed(self._root / "MEMORY.md", DEFAULT_MEMORY_MD)
        except (OSError, UnicodeError) as exc:
            return Err(_storage(f"Cannot initialize memory directory: {exc}"))
        return Ok(None)

    def read_standing(self) -> Result[StandingMemory, AppError]:
        soul = self._read("SOUL.md", DEFAULT_SOUL_MD)
        if is_err(soul):
            return soul
        user = self._read("USER.md", DEFAULT_USER_MD)
        if is_err(user):
            return user
        summary = self._read("MEMORY.md", DEFAULT_MEMORY_MD)
        if is_err(summary):
            return summary
        return Ok(StandingMemory(soul.value, user.value, summary.value))
