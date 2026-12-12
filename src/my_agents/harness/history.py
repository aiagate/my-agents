"""JSON-backed chat history with an out-of-workspace sendable backup."""

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


class HistoryError(Exception):
    """History is unreadable, unwritable, or holds an invalid tool-call pair."""

    def __init__(self, code: str, message: str, detail: str = "") -> None:
        super().__init__(f"{message}: {detail}" if detail else message)
        self.code = code
        self.message = message
        self.detail = detail


def _is_valid_history(messages: Any) -> bool:
    return isinstance(messages, list) and all(
        isinstance(message, dict) and isinstance(message.get("role"), str) for message in messages
    )


def _invalid_pairs(message: str) -> HistoryError:
    return HistoryError("history_invalid_pairs", message)


def validate_chat_history(messages: list[dict[str, Any]]) -> None:
    """Check that every assistant tool_calls group has exactly its tool results."""
    if not _is_valid_history(messages):
        raise HistoryError(
            "history_invalid_schema",
            "history must be a list of objects with a string role",
        )
    if any(message.get("role") not in _VALID_ROLES for message in messages):
        raise HistoryError(
            "history_invalid_schema",
            "history roles must be system, user, assistant or tool",
        )
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "tool":
            raise _invalid_pairs("tool message without an assistant tool_calls")
        if message.get("role") != "assistant" and "tool_calls" in message:
            raise _invalid_pairs("non-assistant message cannot contain tool_calls")
        index += 1
        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or calls is None:
            continue
        if not isinstance(calls, list):
            raise _invalid_pairs("assistant tool_calls must be a list")
        if not calls:
            continue
        call_ids: list[str] = []
        for call in calls:
            call_id = call.get("id") if isinstance(call, dict) else None
            if not isinstance(call_id, str) or not call_id:
                raise _invalid_pairs("assistant tool_calls need non-empty ids")
            function = call.get("function")
            if (
                call.get("type") != "function"
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"]
                or not isinstance(function.get("arguments"), str)
            ):
                raise _invalid_pairs("assistant tool_calls need a function call")
            call_ids.append(call_id)
        if len(set(call_ids)) != len(call_ids):
            raise _invalid_pairs("assistant tool_calls ids must be unique")
        result_ids: list[str] = []
        while index < len(messages) and messages[index].get("role") == "tool":
            tool_id = messages[index].get("tool_call_id")
            if not isinstance(tool_id, str) or not tool_id:
                raise _invalid_pairs("tool message needs a non-empty tool_call_id")
            result_ids.append(tool_id)
            index += 1
        if len(result_ids) != len(call_ids) or set(result_ids) != set(call_ids):
            raise _invalid_pairs("tool results do not match the assistant tool_calls")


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
        workspace = path.parent.resolve()
        self._backup_path = backup_path or workspace.parent / f".{workspace.name}_{path.name}.bak"

    @property
    def path(self) -> Path:
        return self._path

    @property
    def backup_path(self) -> Path:
        return self._backup_path

    def load(self) -> list[dict[str, Any]]:
        if not self._path.exists() and not self._path.is_symlink():
            if self._backup_path.exists() or self._backup_path.is_symlink():
                raise HistoryError("history_corrupted", f"history file is missing: {self._path}")
            return []
        try:
            messages = json.loads(_read_regular(self._path))
        except (OSError, ValueError) as exc:
            raise HistoryError("history_corrupted", f"history file is invalid: {self._path}", str(exc)) from exc
        if not _is_valid_history(messages):
            raise HistoryError(
                "history_corrupted",
                f"history file is invalid: {self._path}",
                "history is not a list of role messages",
            )
        return messages

    def save(self, messages: list[dict[str, Any]], *, update_backup: bool = True) -> None:
        if not _is_valid_history(messages):
            raise HistoryError(
                "history_invalid_schema",
                "history must be a list of objects with a string role",
            )
        if self._path.is_symlink():
            raise HistoryError(
                "history_write_failed",
                f"refusing to write through a symlink: {self._path}",
            )
        if update_backup and self._backup_path.is_symlink():
            raise HistoryError(
                "history_write_failed",
                f"refusing to write through a symlink: {self._backup_path}",
            )
        payload = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            # The backup mirrors the newest sendable state. A half-written
            # tool-call/result pair must never replace it.
            if update_backup and self._is_sendable(messages):
                self._atomic_write(payload, self._backup_path)
            self._atomic_write(payload, self._path)
        except OSError as exc:
            raise HistoryError("history_write_failed", "could not write history", str(exc)) from exc

    def _is_sendable(self, messages: list[dict[str, Any]]) -> bool:
        try:
            validate_chat_history(messages)
        except HistoryError:
            return False
        return True

    def append(self, *new_messages: dict[str, Any]) -> list[dict[str, Any]]:
        messages = [*self.load(), *new_messages]
        self.save(messages)
        return messages

    def _atomic_write(self, text: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def clear(self) -> None:
        self.save([])
