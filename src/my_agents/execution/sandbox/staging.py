import os
import stat
import tempfile
from pathlib import Path


def _read_fd(fd: int) -> bytes:
    chunks: list[bytes] = []
    while chunk := os.read(fd, 65536):
        chunks.append(chunk)
    return b"".join(chunks)


def _read_staged_file(path: str) -> bytes | None:
    """Read a regular file without following symlinks or blocking on FIFOs."""
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        return _read_fd(fd)
    except OSError:
        return None
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> bool:
    """Replace a regular file atomically; refuse to write through a symlink."""
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            return False
        fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        return False
    return True


def _commit_user_note(
    staged_user_note: Path | None,
    user_note_path: Path | None,
    original_user_bytes: bytes | None,
) -> str:
    if staged_user_note is None or user_note_path is None or original_user_bytes is None:
        return ""
    data = _read_staged_file(str(staged_user_note))
    if data is None or data == original_user_bytes:
        return ""
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "\nUSER.md: skipped (invalid UTF-8)"
    if _read_staged_file(str(user_note_path)) != original_user_bytes or not _atomic_write_bytes(user_note_path, data):
        return "\nUSER.md: skipped (host file changed or unavailable)"
    return ""
