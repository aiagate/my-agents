import os
import shutil
import stat
import tempfile
from collections.abc import Callable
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


def _stage_regular_files(source: Path, prefix: str) -> tuple[Path, dict[str, bytes]]:
    """Copy top-level regular files into a per-run staging dir for rw mounting."""
    staging = Path(tempfile.mkdtemp(prefix=prefix))
    originals: dict[str, bytes] = {}
    try:
        with os.scandir(source) as entries:
            for entry in entries:
                if not entry.is_file(follow_symlinks=False):
                    continue
                data = Path(entry.path).read_bytes()
                (staging / entry.name).write_bytes(data)
                originals[entry.name] = data
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging, originals


type VaultWriteCallback = Callable[[Path, os.stat_result | None, os.stat_result], None]


def _atomic_write_bytes(path: Path, data: bytes, on_write: VaultWriteCallback) -> bool:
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
            after = os.fstat(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        return False
    on_write(path, before, after)
    return True


def _create_exclusive(path: Path, data: bytes, on_write: VaultWriteCallback) -> bool:
    """Create a new file only if it does not exist yet."""
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o644)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            after = os.fstat(handle.fileno())
    except OSError:
        return False
    on_write(path, None, after)
    return True


def _commit_inbox_files(staging: Path, inbox: Path, originals: dict[str, bytes], on_write: VaultWriteCallback) -> str:
    """Import new or edited inbox files; deletions never propagate."""
    if inbox.is_symlink() or not inbox.is_dir():
        return "\ninbox: skipped (unsafe directory)"
    imported = 0
    updated = 0
    skipped = 0
    with os.scandir(staging) as entries:
        for entry in entries:
            data = _read_staged_file(entry.path)
            if data is None:
                skipped += 1
                continue
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            original = originals.get(entry.name)
            if original == data:
                continue
            target = inbox / entry.name
            if original is None:
                if _create_exclusive(target, data, on_write):
                    imported += 1
                else:
                    skipped += 1
                continue
            # Only replace an unchanged host file, so a concurrent edit survives.
            if _read_staged_file(str(target)) != original:
                skipped += 1
                continue
            if _atomic_write_bytes(target, data, on_write):
                updated += 1
            else:
                skipped += 1
    if imported == 0 and updated == 0 and skipped == 0:
        return ""
    return f"\ninbox: imported {imported}, updated {updated}, skipped {skipped}"


def _commit_handoffs(staging: Path, handoffs: Path, originals: dict[str, bytes], on_write: VaultWriteCallback) -> str:
    """Copy new or changed staged handoffs back; deletions never propagate."""
    if handoffs.is_symlink() or not handoffs.is_dir():
        return "\nhandoffs: skipped (unsafe directory)"
    committed = 0
    skipped = 0
    with os.scandir(staging) as entries:
        for entry in entries:
            data = _read_staged_file(entry.path)
            if data is None:
                skipped += 1
                continue
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            original = originals.get(entry.name)
            if original == data:
                continue
            target = handoffs / entry.name
            if original is None:
                if _create_exclusive(target, data, on_write):
                    committed += 1
                else:
                    skipped += 1
                continue
            if _read_staged_file(str(target)) != original:
                skipped += 1
                continue
            if _atomic_write_bytes(target, data, on_write):
                committed += 1
            else:
                skipped += 1
    if committed == 0 and skipped == 0:
        return ""
    return f"\nhandoffs: updated {committed}, skipped {skipped}"


def _commit_staged(
    inbox_staging: Path | None,
    inbox: Path | None,
    inbox_originals: dict[str, bytes],
    handoffs_staging: Path | None,
    handoffs: Path | None,
    handoffs_originals: dict[str, bytes],
    staged_user_note: Path | None,
    user_note_path: Path | None,
    original_user_bytes: bytes | None,
    on_write: VaultWriteCallback,
) -> str:
    commit_report = ""
    if inbox_staging is not None and inbox is not None:
        commit_report += _commit_inbox_files(inbox_staging, inbox, inbox_originals, on_write)
    if handoffs_staging is not None and handoffs is not None:
        commit_report += _commit_handoffs(handoffs_staging, handoffs, handoffs_originals, on_write)
    if staged_user_note is not None and user_note_path is not None and original_user_bytes is not None:
        data = _read_staged_file(str(staged_user_note))
        if data is not None and data != original_user_bytes:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                return commit_report + "\nUSER.md: skipped (invalid UTF-8)"
            if _read_staged_file(str(user_note_path)) != original_user_bytes or not _atomic_write_bytes(
                user_note_path, data, on_write
            ):
                commit_report += "\nUSER.md: skipped (host file changed or unavailable)"
    return commit_report
