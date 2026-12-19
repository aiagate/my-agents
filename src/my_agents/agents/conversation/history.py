"""JSON-backed chat history with an out-of-workspace sendable backup."""

import json
import os
import stat
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from ag_ui import core
from pydantic import TypeAdapter
from pydantic_ai.ui.ag_ui import AGUIAdapter

_messages = TypeAdapter(list[core.UserMessage | core.AssistantMessage | core.ToolMessage])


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


def _attachment_prompt_text(part: core.ImagePart | core.AudioPart | core.DocumentPart) -> str:
    meta = part.metadata if isinstance(part.metadata, dict) else {}
    raw_path = meta.get("path")
    path = raw_path if isinstance(raw_path, str) and raw_path.strip() else f"/workspace/attachments/{part.source.value}"
    raw_name = meta.get("filename")
    filename = raw_name if isinstance(raw_name, str) and raw_name.strip() else part.source.value
    mime = part.source.mime_type or "application/octet-stream"
    size = meta.get("size")
    size_text = f", {size} bytes" if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else ""
    hint = (
        "use view_media to inspect or execute_bash to process"
        if part.type in {"image", "audio"}
        else "use execute_bash (pdfinfo/pdftotext/pdftoppm/pdfplumber + Pillow) and view_media to inspect"
    )
    return f"[Attachment ({part.type}): {filename} ({mime}{size_text}) at {path} — {hint}]"


def _flatten_attachments(entry: core.UserMessage) -> core.UserMessage:
    if not isinstance(entry.content, list):
        return entry
    converted: list[core.InputContent] = []
    for part in entry.content:
        if isinstance(part, core.TextPart):
            converted.append(part)
        elif isinstance(part, core.ImagePart | core.AudioPart | core.DocumentPart) and isinstance(
            part.source, core.FileSource
        ):
            converted.append(core.TextPart(text=_attachment_prompt_text(part)))
        else:
            raise ValueError("only uploaded file attachments are permitted")
    return entry.model_copy(update={"content": converted})


def _prefix_timestamp(entry: core.UserMessage, timestamp: str) -> core.UserMessage:
    if isinstance(entry.content, str):
        prefix = f"[{timestamp}]\n"
        if entry.content.startswith(prefix):
            return entry.model_copy(update={"content": entry.content})
        return entry.model_copy(update={"content": prefix + entry.content})
    if isinstance(entry.content, list):
        prefix = f"[{timestamp}]"
        first = entry.content[0] if entry.content else None
        if isinstance(first, core.TextPart) and (first.text == prefix or first.text.startswith(f"{prefix}\n")):
            return entry.model_copy(update={"content": entry.content})
        return entry.model_copy(update={"content": [core.TextPart(text=prefix), *entry.content]})
    return entry


def _convert_history(messages: list[dict[str, Any]], *, require_pairs: bool):
    try:
        timestamps: list[str | None] = []
        normalized = []
        for i, message in enumerate(messages):
            item = dict(message, id=str(i))
            timestamp = item.get("timestamp")
            if isinstance(timestamp, str) and timestamp:
                timestamps.append(timestamp)
            else:
                timestamps.append(None)
                item.pop("timestamp", None)
            normalized.append(item)
        entries = _messages.validate_python(normalized)
        pending: set[str] = set()
        for entry in entries:
            if isinstance(entry, core.ToolMessage):
                if require_pairs:
                    if entry.tool_call_id not in pending:
                        raise ValueError("unmatched tool result")
                    pending.remove(entry.tool_call_id)
            elif pending and require_pairs:
                raise ValueError("missing tool result")
            elif isinstance(entry, core.AssistantMessage):
                for call in entry.tool_calls or ():
                    if not call.id or (require_pairs and call.id in pending):
                        raise ValueError("invalid tool call id")
                    if require_pairs:
                        pending.add(call.id)
            elif isinstance(entry.content, list):
                for part in entry.content:
                    if not isinstance(part, core.TextPart) and not (
                        isinstance(part, core.ImagePart | core.AudioPart | core.DocumentPart)
                        and isinstance(part.source, core.FileSource)
                        and bool(part.source.value.strip())
                    ):
                        raise ValueError("only uploaded file attachments are permitted")
        if require_pairs and pending:
            raise ValueError("missing tool result")
        entries = [
            _prefix_timestamp(_flatten_attachments(entry), timestamp)
            if timestamp is not None and isinstance(entry, core.UserMessage)
            else (_flatten_attachments(entry) if isinstance(entry, core.UserMessage) else entry)
            for entry, timestamp in zip(entries, timestamps, strict=True)
        ]
        return AGUIAdapter.load_messages(entries)
    except ValueError as exc:
        raise HistoryError("history_invalid_schema", "Invalid conversation history") from exc


def model_history(messages: list[dict[str, Any]]):
    """Validate editable AG-UI history, including call pairs that span multiple entries."""
    return _convert_history(messages, require_pairs=True)


def read_model_history(messages: list[dict[str, Any]]):
    """Convert editable AG-UI history while a tool call may still be waiting for its result."""
    return _convert_history(messages, require_pairs=False)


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
    def __init__(self, path: Path) -> None:
        self._path = path
        # Keep the backup outside the workspace so model edits cannot reach it.
        workspace = path.parent.resolve()
        self._backup_path = workspace.parent / f".{workspace.name}_{path.name}.bak"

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

    def save(self, messages: list[dict[str, Any]]) -> None:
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
        if self._backup_path.is_symlink():
            raise HistoryError(
                "history_write_failed",
                f"refusing to write through a symlink: {self._backup_path}",
            )
        payload = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            # The backup mirrors the newest sendable state. A half-written
            # tool-call/result pair must never replace it.
            if self._is_sendable(messages):
                self._atomic_write(payload, self._backup_path)
            self._atomic_write(payload, self._path)
        except OSError as exc:
            raise HistoryError("history_write_failed", "could not write history", str(exc)) from exc

    def _is_sendable(self, messages: list[dict[str, Any]]) -> bool:
        try:
            model_history(messages)
        except HistoryError:
            return False
        return True

    def append(self, *new_messages: dict[str, Any]) -> list[dict[str, Any]]:
        messages = [*self.load(), *new_messages]
        self.save(messages)
        return messages

    def interrupt(self, pending: list[str] | None) -> None:
        """Close only the interrupted batch if the file still contains its calls."""
        messages = self.load()
        i = len(messages) - 1
        while i >= 0 and messages[i]["role"] == "tool":
            i -= 1
        if i < 0 or messages[i]["role"] != "assistant":
            return
        answered = {item["tool_call_id"] for item in messages[i + 1 :]}
        missing = [c["id"] for c in messages[i].get("tool_calls", []) if c["id"] not in answered]
        if missing and (pending is None or missing == pending):
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            self.append(
                *(
                    {"role": "tool", "tool_call_id": id_, "content": "interrupted", "timestamp": timestamp}
                    for id_ in missing
                )
            )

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
