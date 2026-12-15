"""Daily consolidation: file ``00_inbox`` notes into long-term memory.

Deterministic on purpose: an inbox note is copied verbatim into ``10_memory``
with generated front matter, the inbox file is then moved to ``99_archive``,
and the generated part of ``MEMORY.md`` is refreshed. A note whose ``source``
is already recorded with the same content is only archived, so a rerun never
ingests it twice and an interrupted run never loses the original. The same file
name with different content is a new note. Hand-written index text outside the
generated block is preserved.
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from my_agents.memory.policy import (
    INBOX_DIR,
    MEMORY_DIR,
    NoteStore,
    VaultRole,
)

NOTE_TYPES = ("user", "decision", "rule", "mistake", "project", "reference")
_TYPE_SUBDIRS: dict[str, str] = {
    "user": "decisions",
    "decision": "decisions",
    "project": "decisions",
    "reference": "decisions",
    "rule": "rules",
    "mistake": "mistakes",
}
_MEMORY_HEADER = "# Memory\n\n"
_INDEX_BEGIN = "<!-- my-agents:index:begin -->"
_INDEX_END = "<!-- my-agents:index:end -->"
_INDEX_MARKERS = re.compile(r"<!-- my-agents:index:(?:begin|end) -->[ \t]*\n?")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_MAX_ID_ATTEMPTS = 100

__all__ = ["NOTE_TYPES", "ConsolidationReport", "DailyConsolidation"]


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    processed_inbox: tuple[str, ...] = ()
    promoted: tuple[str, ...] = ()
    archived: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    index_updated: bool = False


def _split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Return the YAML front matter (if any) and the remaining body."""
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        return {}, text
    try:
        loaded = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError:
        return {}, text
    if not isinstance(loaded, dict):
        return {}, text
    return loaded, "\n".join(lines[end + 1 :]).strip("\n")


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value.strip() if isinstance(value, str) else ""


def _slug(value: str) -> str:
    return _UNSAFE.sub("-", value).strip("-") or "note"


def _note_type(data: dict[str, Any]) -> str:
    note_type = _text(data, "type")
    return note_type if note_type in NOTE_TYPES else "reference"


def _area(data: dict[str, Any]) -> str:
    return _text(data, "area") or "general"


def _created(data: dict[str, Any]) -> str:
    value = data.get("created")
    if isinstance(value, date):
        text = value.isoformat()
    else:
        text = _text(data, "created")
    return text if _DATE_RE.fullmatch(text) else date.today().isoformat()


def _base_id(data: dict[str, Any], name: str) -> str:
    given = _text(data, "id")
    if _SLUG_RE.fullmatch(given):
        return given
    return f"{date.today().isoformat()}-{_slug(Path(name).stem)}"


def _unique_id(base: str, used: set[str]) -> str:
    candidate, index = base, 2
    while candidate in used:
        candidate = f"{base}-{index}"
        index += 1
    used.add(candidate)
    return candidate


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _body_digest(body: str) -> str:
    normalized = "\n".join(line.rstrip() for line in body.splitlines()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _render(note_id: str, note_type: str, area: str, created: str, source: str, digest: str, body: str) -> str:
    front_matter = {
        "id": note_id,
        "type": note_type,
        "area": area,
        "status": "active",
        "created": created,
        "source": source,
        "source_digest": digest,
    }
    dumped = yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True, default_flow_style=False)
    text = f"---\n{dumped.strip()}\n---\n"
    return f"{text}{body.rstrip()}\n" if body.strip() else text


def _title(note_id: str, body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped
    return note_id


def _index_block(lines: list[str]) -> str:
    return f"{_INDEX_BEGIN}\n{''.join(f'{line}\n' for line in lines)}{_INDEX_END}\n"


def _compose_index(existing: str, lines: list[str]) -> str:
    """Rewrite the generated index block and keep hand-written text as-is."""
    begin = existing.find(_INDEX_BEGIN)
    end = existing.find(_INDEX_END, begin + len(_INDEX_BEGIN)) if begin >= 0 else -1
    if begin >= 0 and end >= 0:
        tail = existing[end + len(_INDEX_END) :]
        tail = tail[2:] if tail.startswith("\r\n") else tail[1:] if tail.startswith("\n") else tail
        return f"{existing[:begin]}{_index_block(lines)}{tail}"
    # An index without markers was written by hand: only ever append, and leave
    # it alone while there is nothing generated to add.
    hand_written = _INDEX_MARKERS.sub("", existing).rstrip("\n")
    if not hand_written.strip():
        return existing if not lines else f"{_MEMORY_HEADER}{_index_block(lines)}"
    if not lines:
        return existing
    return f"{hand_written}\n\n{_index_block(lines)}"


class DailyConsolidation:
    """One serialized batch that files inbox notes into memory."""

    def __init__(self, vault: NoteStore) -> None:
        if vault.role is not VaultRole.CONSOLIDATION:
            raise PermissionError("daily consolidation requires the consolidation role")
        self._vault = vault
        self._lock = asyncio.Lock()

    async def run(self) -> ConsolidationReport:
        async with self._lock:
            return self._run_once()

    def _run_once(self) -> ConsolidationReport:
        notes = self._vault.list_notes(INBOX_DIR)
        # Only notes directly in the inbox are ready; subfolders stay untouched.
        notes = [path for path in notes if len(path.parts) == 2]
        memory = self._memory_notes()
        # A source may be ingested more than once (edited note, new content), so
        # duplicate detection needs the content, not only the file name.
        ingested_text: dict[str, set[str]] = {}
        ingested_body: dict[str, set[str]] = {}
        for _, data, body in memory:
            source = _text(data, "source")
            if not source:
                continue
            stored = _text(data, "source_digest")
            if stored:
                ingested_text.setdefault(source, set()).add(stored)
            else:
                # Notes written before digests were recorded dedupe by body.
                ingested_body.setdefault(source, set()).add(_body_digest(body))
        used = {_text(data, "id") or path.stem for path, data, _ in memory}
        promoted: list[str] = []
        archived: list[str] = []
        skipped: list[str] = []
        for rel_path in notes:
            name = rel_path.name
            try:
                text = self._vault.read_note(rel_path)
            except (OSError, ValueError):
                # Leave the file untouched for a later run or a manual fix.
                skipped.append(name)
                continue
            source = f"{INBOX_DIR}/{name}"
            digest = _text_digest(text)
            data, body = _split_front_matter(text)
            if digest in ingested_text.get(source, ()) or _body_digest(body) in ingested_body.get(source, ()):
                archived.append(self._archive(rel_path))
                skipped.append(name)
                continue
            note_type = _note_type(data)
            base = _base_id(data, name)
            note_id = _unique_id(base, used)
            for _ in range(_MAX_ID_ATTEMPTS):
                try:
                    self._vault.create_memory_note(
                        f"{MEMORY_DIR}/{_TYPE_SUBDIRS[note_type]}/{note_id}.md",
                        _render(note_id, note_type, _area(data), _created(data), source, digest, body),
                    )
                except FileExistsError:
                    note_id = _unique_id(base, used)
                    continue
                break
            else:
                raise FileExistsError(f"cannot allocate a memory note id for {name}")
            promoted.append(note_id)
            ingested_text.setdefault(source, set()).add(digest)
            archived.append(self._archive(rel_path))
        return ConsolidationReport(
            processed_inbox=tuple(path.name for path in notes),
            promoted=tuple(promoted),
            archived=tuple(archived),
            skipped=tuple(skipped),
            index_updated=self._update_index(),
        )

    def _archive(self, rel_path: Path) -> str:
        return self._vault.archive_note(rel_path).relative_to(self._vault.root).as_posix()

    def _memory_notes(self) -> list[tuple[Path, dict[str, Any], str]]:
        notes: list[tuple[Path, dict[str, Any], str]] = []
        for rel_path in self._vault.list_notes(MEMORY_DIR):
            try:
                text = self._vault.read_note(rel_path)
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot read memory note {rel_path.as_posix()}: {exc}") from exc
            data, body = _split_front_matter(text)
            notes.append((rel_path, data, body))
        return notes

    def _update_index(self) -> bool:
        existing = self._vault.read_memory_index()
        content = _compose_index(existing, self._index_lines())
        if content == existing:
            return False
        self._vault.write_memory_index(content)
        return True

    def _index_lines(self) -> list[str]:
        lines: list[str] = []
        for path, data, body in self._memory_notes():
            if _text(data, "status") == "replaced":
                continue
            note_id = _text(data, "id") or path.stem
            note_type = _text(data, "type") or "reference"
            lines.append(f"- [{note_id}] ({note_type}/{_area(data)}) {_title(note_id, body)} — `{path.as_posix()}`")
        return lines
