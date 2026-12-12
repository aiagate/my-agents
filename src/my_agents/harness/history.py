"""Simple JSON-backed chat history file."""

import json
from pathlib import Path
from typing import Any


class HistoryStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        raw = self._path.read_text(encoding="utf-8")
        if not raw.strip():
            return []
        messages = json.loads(raw)
        if not isinstance(messages, list):
            raise ValueError(f"history must be a JSON array: {self._path}")
        return messages

    def save(self, messages: list[dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def append(self, message: dict[str, Any]) -> None:
        messages = self.load()
        messages.append(message)
        self.save(messages)

    def clear(self) -> None:
        self.save([])
