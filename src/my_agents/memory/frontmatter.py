"""YAML front matter parsing and rendering for Obsidian vault notes."""

import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Literal, cast

import yaml

from my_agents.result import AppError, Err, Ok, Result

type NoteType = Literal["user", "decision", "rule", "mistake", "project", "reference"]
type NoteStatus = Literal["active", "replaced", "unmerged"]

NOTE_TYPES: tuple[NoteType, ...] = (
    "user",
    "decision",
    "rule",
    "mistake",
    "project",
    "reference",
)
NOTE_STATUSES: tuple[NoteStatus, ...] = ("active", "replaced", "unmerged")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class NoteFrontMatter:
    id: str
    type: NoteType
    area: str
    status: NoteStatus
    created: str
    replaced_by: str = ""
    source: str = "session"


@dataclass(frozen=True, slots=True)
class NoteDocument:
    frontmatter: NoteFrontMatter
    body: str
    path: Path | None = None

    @property
    def title(self) -> str:
        for line in self.body.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                return stripped
        return ""


def _invalid(message: str) -> Err[AppError]:
    return Err(AppError("invalid_note", message))


def _text(
    value: object, field: str, *, allow_empty: bool = False
) -> Result[str, AppError]:
    if not isinstance(value, str):
        return _invalid(f"{field} must be a string")
    stripped = value.strip()
    if not stripped and not allow_empty:
        return _invalid(f"{field} must not be empty")
    return Ok(stripped)


def _created(value: object) -> Result[str, AppError]:
    # PyYAML resolves unquoted YYYY-MM-DD values to date objects.
    if isinstance(value, date) and not isinstance(value, bool):
        value = value.isoformat()
    checked = _text(value, "created")
    if isinstance(checked, Err):
        return checked
    if not _DATE_RE.fullmatch(checked.value):
        return _invalid("created must be YYYY-MM-DD")
    try:
        date.fromisoformat(checked.value)
    except ValueError:
        return _invalid("created must be a real calendar date")
    return checked


def _frontmatter(data: dict[str, object]) -> Result[NoteFrontMatter, AppError]:
    note_id = _text(data.get("id"), "id")
    if isinstance(note_id, Err):
        return note_id
    note_type = _text(data.get("type"), "type")
    if isinstance(note_type, Err):
        return note_type
    if note_type.value not in NOTE_TYPES:
        return _invalid(f"type must be one of {', '.join(NOTE_TYPES)}")
    area = _text(data.get("area"), "area")
    if isinstance(area, Err):
        return area
    status = _text(data.get("status"), "status")
    if isinstance(status, Err):
        return status
    if status.value not in NOTE_STATUSES:
        return _invalid(f"status must be one of {', '.join(NOTE_STATUSES)}")
    created = _created(data.get("created"))
    if isinstance(created, Err):
        return created
    replaced_by = _text(data.get("replaced_by", ""), "replaced_by", allow_empty=True)
    if isinstance(replaced_by, Err):
        return replaced_by
    source = _text(data.get("source", "session"), "source")
    if isinstance(source, Err):
        return source
    return Ok(
        NoteFrontMatter(
            id=note_id.value,
            type=cast(NoteType, note_type.value),
            area=area.value,
            status=cast(NoteStatus, status.value),
            created=created.value,
            replaced_by=replaced_by.value,
            source=source.value,
        )
    )


def _split(text: str) -> Result[tuple[dict[str, object], list[str]], AppError]:
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return _invalid("missing YAML front matter")
    end = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end is None:
        return _invalid("unterminated YAML front matter")
    try:
        loaded = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        return _invalid(f"invalid YAML front matter: {exc}")
    if not isinstance(loaded, dict):
        return _invalid("YAML front matter must be a mapping")
    return Ok((cast(dict[str, object], loaded), lines[end + 1 :]))


def parse_note(text: str, path: Path | None = None) -> Result[NoteDocument, AppError]:
    split = _split(text)
    if isinstance(split, Err):
        return split
    data, rest = split.value
    frontmatter = _frontmatter(data)
    if isinstance(frontmatter, Err):
        return frontmatter

    body = "\n".join(rest).rstrip("\n")
    return Ok(NoteDocument(frontmatter.value, body, path))


def render_note(doc: NoteDocument) -> str:
    dumped = yaml.safe_dump(
        asdict(doc.frontmatter),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).strip("\n")
    body = doc.body.rstrip("\n")
    if body:
        return f"---\n{dumped}\n---\n{body}\n"
    return f"---\n{dumped}\n---\n"
