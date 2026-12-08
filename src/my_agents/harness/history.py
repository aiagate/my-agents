"""Native OpenAI history file. No auto-summarization or threshold trimming."""

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from my_agents.result import AppError, Err, Ok, Result

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


def _is_valid_history(messages: Any) -> bool:
    return isinstance(messages, list) and all(
        isinstance(message, dict) and isinstance(message.get("role"), str)
        for message in messages
    )


def _invalid_pairs(message: str) -> AppError:
    return AppError("history_invalid_pairs", message)


def validate_chat_history(
    messages: list[dict[str, Any]],
) -> Result[None, AppError]:
    """Check that every assistant tool_calls group has exactly its tool results."""
    if not _is_valid_history(messages):
        return Err(
            AppError(
                "history_invalid_schema",
                "history must be a list of objects with a string role",
            )
        )
    if any(message.get("role") not in _VALID_ROLES for message in messages):
        return Err(
            AppError(
                "history_invalid_schema",
                "history roles must be system, user, assistant or tool",
            )
        )
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "tool":
            return Err(_invalid_pairs("tool message without an assistant tool_calls"))
        if message.get("role") != "assistant" and "tool_calls" in message:
            return Err(
                _invalid_pairs("non-assistant message cannot contain tool_calls")
            )
        index += 1
        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or calls is None:
            continue
        if not isinstance(calls, list):
            return Err(_invalid_pairs("assistant tool_calls must be a list"))
        if not calls:
            continue
        call_ids: list[str] = []
        for call in calls:
            call_id = call.get("id") if isinstance(call, dict) else None
            if not isinstance(call_id, str) or not call_id:
                return Err(_invalid_pairs("assistant tool_calls need non-empty ids"))
            function = call.get("function")
            if (
                call.get("type") != "function"
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"]
                or not isinstance(function.get("arguments"), str)
            ):
                return Err(_invalid_pairs("assistant tool_calls need a function call"))
            call_ids.append(call_id)
        if len(set(call_ids)) != len(call_ids):
            return Err(_invalid_pairs("assistant tool_calls ids must be unique"))
        result_ids: list[str] = []
        while index < len(messages) and messages[index].get("role") == "tool":
            tool_id = messages[index].get("tool_call_id")
            if not isinstance(tool_id, str) or not tool_id:
                return Err(
                    _invalid_pairs("tool message needs a non-empty tool_call_id")
                )
            result_ids.append(tool_id)
            index += 1
        if len(result_ids) != len(call_ids) or set(result_ids) != set(call_ids):
            return Err(
                _invalid_pairs("tool results do not match the assistant tool_calls")
            )
    return Ok(None)


def _read_regular(path: Path) -> str:
    """Read a regular file without following symlinks or blocking on FIFOs."""
    if path.is_symlink():
        raise OSError(f"refusing to read symlink: {path}")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise OSError(f"not a regular file: {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as file:
        return file.read()


class HistoryStore:
    def __init__(self, path: Path, *, backup_path: Path | None = None) -> None:
        self._path = path
        # Keep the backup outside the workspace so model edits cannot reach it.
        workspace = path.parent
        outside = (
            workspace.parent if workspace.parent != workspace else workspace / ".."
        )
        self._backup_path = (
            backup_path if backup_path is not None else outside / f".{path.name}.bak"
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def backup_path(self) -> Path:
        return self._backup_path

    def load(self) -> Result[list[dict[str, Any]], AppError]:
        if not self._path.exists() and not self._path.is_symlink():
            return self._restore_missing()
        try:
            messages = json.loads(_read_regular(self._path))
        except (OSError, ValueError) as exc:
            return self._recover(exc)
        if _is_valid_history(messages):
            return Ok(messages)
        return self._recover(ValueError("history is not a list of role messages"))

    def save(
        self,
        messages: list[dict[str, Any]],
        *,
        update_backup: bool = True,
    ) -> Result[None, AppError]:
        if not _is_valid_history(messages):
            return Err(
                AppError(
                    "history_invalid_schema",
                    "history must be a list of objects with a string role",
                )
            )
        if self._path.is_symlink():
            return Err(
                AppError(
                    "history_write_failed",
                    f"refusing to write through a symlink: {self._path}",
                )
            )
        if update_backup and self._backup_path.is_symlink():
            return Err(
                AppError(
                    "history_write_failed",
                    f"refusing to write through a symlink: {self._backup_path}",
                )
            )
        payload = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            # The backup mirrors the newest sendable state. A half-written
            # tool-call/result pair must never replace it.
            if update_backup and validate_chat_history(messages).is_ok():
                self._atomic_write(payload, self._backup_path)
            self._atomic_write(payload, self._path)
        except OSError as exc:
            return Err(
                AppError("history_write_failed", "could not write history", str(exc))
            )
        return Ok(None)

    def append(
        self, *new_messages: dict[str, Any]
    ) -> Result[list[dict[str, Any]], AppError]:
        loaded = self.load()
        if isinstance(loaded, Err):
            return Err(loaded.error)
        messages = [*loaded.value, *new_messages]
        saved = self.save(messages)
        if isinstance(saved, Err):
            return Err(saved.error)
        return Ok(messages)

    def _read_backup(self) -> list[dict[str, Any]] | None:
        try:
            backup = json.loads(_read_regular(self._backup_path))
        except (OSError, ValueError):
            return None
        if not isinstance(backup, list) or not validate_chat_history(backup).is_ok():
            return None
        return backup

    def restore_backup(self) -> Result[list[dict[str, Any]], AppError]:
        """Replace the history file with the newest sendable backup."""
        backup = self._read_backup()
        if backup is None:
            return Err(
                AppError("history_corrupted", "no valid history backup to restore")
            )
        try:
            self._atomic_write(
                json.dumps(backup, ensure_ascii=False, indent=2), self._path
            )
        except OSError as exc:
            return Err(
                AppError(
                    "history_corrupted",
                    "could not restore history from backup",
                    str(exc),
                )
            )
        return Ok(backup)

    def _restore_missing(self) -> Result[list[dict[str, Any]], AppError]:
        backup = self._read_backup()
        if backup is not None:
            try:
                self._atomic_write(
                    json.dumps(backup, ensure_ascii=False, indent=2), self._path
                )
            except OSError as exc:
                return Err(
                    AppError(
                        "history_corrupted",
                        "history file was missing and could not be restored",
                        str(exc),
                    )
                )
            return Err(
                AppError(
                    "history_corrupted",
                    "history file was missing and restored from backup",
                )
            )
        if self._backup_path.exists() or self._backup_path.is_symlink():
            return Err(
                AppError(
                    "history_corrupted",
                    "history file is missing and the backup is unusable",
                )
            )
        return Ok([])

    def _recover(self, exc: Exception) -> Err[AppError]:
        backup = self._read_backup()
        if backup is not None:
            try:
                self._atomic_write(
                    json.dumps(backup, ensure_ascii=False, indent=2), self._path
                )
            except OSError:
                pass
        return Err(
            AppError(
                "history_corrupted",
                f"history file is invalid: {self._path}",
                str(exc),
            )
        )

    def _atomic_write(self, text: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
