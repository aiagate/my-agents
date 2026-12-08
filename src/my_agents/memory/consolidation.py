"""Daily consolidation batch: inbox notes to long-term memory, index and git."""

import asyncio
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

from my_agents.llm import LLMClient
from my_agents.memory.frontmatter import (
    NOTE_TYPES,
    NoteDocument,
    NoteFrontMatter,
    NoteType,
)
from my_agents.memory.vault import VaultAdapter, VaultRole
from my_agents.result import AppError, Err, Ok, Result

_COMMIT_MESSAGE = "consolidation: daily memory batch"
_SLUG_SANITIZER = re.compile(r"[^A-Za-z0-9_-]+")

CONSOLIDATION_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "daily_consolidation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "promotions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slug": {"type": "string"},
                            "type": {"type": "string", "enum": list(NOTE_TYPES)},
                            "area": {"type": "string"},
                            "title": {"type": "string"},
                            "why": {"type": "string"},
                            "how_to_apply": {"type": "string"},
                            "replaces_id": {"type": "string"},
                            "source_notes": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": [
                            "slug",
                            "type",
                            "area",
                            "title",
                            "why",
                            "how_to_apply",
                            "replaces_id",
                            "source_notes",
                        ],
                        "additionalProperties": False,
                    },
                },
                "discarded_notes": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["promotions", "discarded_notes"],
            "additionalProperties": False,
        },
    },
}

_SYSTEM_PROMPT = (
    "You consolidate the Obsidian vault of a personal agent.\n"
    "1. Read the unmerged 00_inbox notes, the current MEMORY.md index and the"
    " active 10_memory notes.\n"
    "2. Keep only durable facts, rules, decisions and mistakes. Drop chatter,"
    " duplicates and already-recorded facts.\n"
    "3. For each durable fact emit one promotion: a path-safe lower-case slug,"
    " a type from the schema, an area, a one-line title, why it exists and how"
    " to apply it.\n"
    "4. Set source_notes to the non-empty list of 00_inbox file names that"
    " produced the promotion.\n"
    "5. If a promotion supersedes an active memory, put that memory's id in"
    " replaces_id. Never delete or edit memory files yourself.\n"
    "6. List the inbox file names that produced no promotion in"
    " discarded_notes. Every loaded 00_inbox file name must appear in exactly"
    " one of source_notes or discarded_notes.\n"
    "Reply with only the JSON object required by the response schema."
)


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    processed_inbox: int
    promoted_ids: tuple[str, ...]
    replaced_ids: tuple[str, ...]
    archived_files: tuple[str, ...]
    committed: bool
    commit_sha: str


@dataclass(frozen=True, slots=True)
class _Promotion:
    slug: str
    type: NoteType
    area: str
    title: str
    why: str
    how_to_apply: str
    replaces_id: str
    source_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Plan:
    promotions: tuple[_Promotion, ...]
    discarded_notes: tuple[str, ...]


def _llm_error(message: str, detail: object = "") -> AppError:
    return AppError("consolidation_llm_failed", message, str(detail) if detail else "")


def _string(
    value: object, field: str, *, allow_empty: bool = False
) -> Result[str, AppError]:
    if not isinstance(value, str):
        return Err(_llm_error(f"{field} must be a string"))
    stripped = value.strip()
    if not stripped and not allow_empty:
        return Err(_llm_error(f"{field} must not be empty"))
    return Ok(stripped)


def _string_list(
    value: object, field: str, *, allow_empty: bool = False
) -> Result[tuple[str, ...], AppError]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return Err(_llm_error(f"{field} must be a list of strings"))
    items: list[str] = []
    for item in value:
        stripped = item.strip()
        if not stripped:
            return Err(_llm_error(f"{field} must not contain empty names"))
        items.append(stripped)
    if not items and not allow_empty:
        return Err(_llm_error(f"{field} must not be empty"))
    return Ok(tuple(items))


def _safe_slug(value: str) -> str | None:
    slug = _SLUG_SANITIZER.sub("-", value).strip("-")
    return slug or None


def _promotion(raw: object, index: int) -> Result[_Promotion, AppError]:
    if not isinstance(raw, dict):
        return Err(_llm_error(f"promotions[{index}] must be an object"))
    values: dict[str, str] = {}
    required = {
        "slug": False,
        "type": False,
        "area": False,
        "title": False,
        "why": True,
        "how_to_apply": True,
        "replaces_id": True,
    }
    for field, allow_empty in required.items():
        checked = _string(
            raw.get(field),
            f"promotions[{index}].{field}",
            allow_empty=allow_empty,
        )
        if isinstance(checked, Err):
            return checked
        values[field] = checked.value
    if values["type"] not in NOTE_TYPES:
        return Err(
            _llm_error(
                f"promotions[{index}].type must be one of {', '.join(NOTE_TYPES)}"
            )
        )
    slug = _safe_slug(values["slug"])
    if slug is None:
        return Err(_llm_error(f"promotions[{index}].slug is not path-safe"))
    source_notes = _string_list(
        raw.get("source_notes"), f"promotions[{index}].source_notes"
    )
    if isinstance(source_notes, Err):
        return source_notes
    return Ok(
        _Promotion(
            slug=slug,
            type=cast(NoteType, values["type"]),
            area=values["area"],
            title=values["title"],
            why=values["why"],
            how_to_apply=values["how_to_apply"],
            replaces_id=values["replaces_id"],
            source_notes=source_notes.value,
        )
    )


def _parse_plan(content: str) -> Result[_Plan, AppError]:
    try:
        data = json.loads(content)
    except (TypeError, ValueError) as exc:
        return Err(_llm_error("consolidation output is not valid JSON", exc))
    if not isinstance(data, dict):
        return Err(_llm_error("consolidation output is not an object"))
    raw_promotions = data.get("promotions")
    raw_discarded = data.get("discarded_notes")
    if not isinstance(raw_promotions, list):
        return Err(_llm_error("promotions must be a list"))
    discarded = _string_list(raw_discarded, "discarded_notes", allow_empty=True)
    if isinstance(discarded, Err):
        return discarded
    promotions: list[_Promotion] = []
    for index, raw in enumerate(raw_promotions):
        promotion = _promotion(raw, index)
        if isinstance(promotion, Err):
            return promotion
        promotions.append(promotion.value)
    return Ok(_Plan(tuple(promotions), discarded.value))


def _validate_plan(
    plan: _Plan, inbox_names: set[str], active_ids: set[str]
) -> AppError | None:
    covered: set[str] = set()
    for index, promotion in enumerate(plan.promotions):
        for name in promotion.source_notes:
            if name not in inbox_names:
                return _llm_error(
                    f"promotions[{index}].source_notes names an unknown inbox file",
                    name,
                )
            covered.add(name)
    for name in plan.discarded_notes:
        if name not in inbox_names:
            return _llm_error("discarded_notes names an unknown inbox file", name)
        covered.add(name)
    promoted_names = {
        name for promotion in plan.promotions for name in promotion.source_notes
    }
    overlap = promoted_names & set(plan.discarded_notes)
    if overlap:
        return _llm_error(
            "inbox files must not be both promoted and discarded",
            ", ".join(sorted(overlap)),
        )
    missing = inbox_names - covered
    if missing:
        return _llm_error(
            "plan does not account for every inbox file",
            ", ".join(sorted(missing)),
        )
    replaced_seen: set[str] = set()
    for index, promotion in enumerate(plan.promotions):
        if not promotion.replaces_id:
            continue
        if promotion.replaces_id not in active_ids:
            return _llm_error(
                f"promotions[{index}].replaces_id is not an active memory",
                promotion.replaces_id,
            )
        if promotion.replaces_id in replaced_seen:
            return _llm_error(
                "multiple promotions replace the same memory",
                promotion.replaces_id,
            )
        replaced_seen.add(promotion.replaces_id)
    return None


def _unique_id(today: str, slug: str, used: set[str]) -> str:
    base = f"{today}-{slug}"
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}-{index}"
        index += 1
    used.add(candidate)
    return candidate


def _render_context(
    memory_index: str, inbox: list[NoteDocument], active: list[NoteDocument]
) -> str:
    lines = ["## Current MEMORY.md", memory_index.strip() or "(empty)", ""]
    lines.append("## Active 10_memory notes")
    if active:
        lines.extend(
            f"- id={note.frontmatter.id} type={note.frontmatter.type}"
            f" area={note.frontmatter.area} title={note.title or note.frontmatter.id}"
            for note in active
        )
    else:
        lines.append("(none)")
    lines.extend(("", "## Unmerged 00_inbox notes"))
    for note in inbox:
        name = note.path.name if note.path is not None else note.frontmatter.id
        lines.extend(
            (
                f"### {name} (id={note.frontmatter.id})",
                note.body,
                "",
            )
        )
    return "\n".join(lines)


def _git(root: Path, *args: str) -> Result[subprocess.CompletedProcess[str], AppError]:
    try:
        return Ok(
            subprocess.run(
                # Literal pathspecs: note[1].md must not glob-match note1.md.
                ["git", "--literal-pathspecs", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                check=False,
            )
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Err(AppError("vault_git_failed", "git is unavailable", str(exc)))


def _commit_vault(root: Path, paths: set[str]) -> Result[tuple[bool, str], AppError]:
    # A moved inbox file can be untracked, and git rejects a missing pathspec.
    commit_paths: list[str] = []
    for relative in sorted(paths):
        candidate = root / relative
        if candidate.exists() or candidate.is_symlink():
            commit_paths.append(relative)
            continue
        tracked = _git(root, "ls-files", "--error-unmatch", "--", relative)
        if isinstance(tracked, Err):
            return tracked
        if tracked.value.returncode == 0:
            commit_paths.append(relative)
    if not commit_paths:
        return Ok((False, ""))
    added = _git(root, "add", "-A", "--", *commit_paths)
    if isinstance(added, Err):
        return added
    if added.value.returncode != 0:
        return Err(AppError("vault_git_failed", "git add failed", added.value.stderr))
    status = _git(root, "status", "--porcelain", "--", *commit_paths)
    if isinstance(status, Err):
        return status
    if status.value.returncode != 0:
        return Err(
            AppError("vault_git_failed", "git status failed", status.value.stderr)
        )
    if not status.value.stdout.strip():
        return Ok((False, ""))
    committed = _git(
        root,
        "-c",
        "user.name=my-agents",
        "-c",
        "user.email=my-agents@localhost",
        "commit",
        "--only",
        "-q",
        "-m",
        _COMMIT_MESSAGE,
        "--",
        *commit_paths,
    )
    if isinstance(committed, Err):
        return committed
    if committed.value.returncode != 0:
        return Err(
            AppError("vault_git_failed", "git commit failed", committed.value.stderr)
        )
    head = _git(root, "rev-parse", "HEAD")
    if isinstance(head, Err):
        return head
    if head.value.returncode != 0:
        return Err(
            AppError("vault_git_failed", "git rev-parse failed", head.value.stderr)
        )
    return Ok((True, head.value.stdout.strip()))


def _vault_relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _archive_destination(
    root: Path, path: Path, reserved: set[Path] | None = None
) -> Path:
    # Mirror archive_inbox_file so the pending state names the real destination.
    archive = root / "99_archive"
    destination = archive / path.name
    index = 1
    while (
        destination.exists()
        or destination.is_symlink()
        or (reserved is not None and destination in reserved)
    ):
        index += 1
        destination = archive / f"{path.stem}-{index}{path.suffix}"
    if reserved is not None:
        reserved.add(destination)
    return destination


def _load_pending_paths(path: Path) -> set[str]:
    """Restore the pending commit set written before an interrupted commit."""
    if path.is_symlink() or not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(data, list):
        return set()
    return {
        item
        for item in data
        if isinstance(item, str)
        and not Path(item).is_absolute()
        and ".." not in Path(item).parts
    }


def _save_pending_paths(path: Path, paths: set[str]) -> Result[None, AppError]:
    temp = path.with_name(f"{path.name}.tmp")
    try:
        temp.write_text(json.dumps(sorted(paths)), encoding="utf-8")
        os.replace(temp, path)
    except OSError as exc:
        return Err(
            AppError("vault_io_failed", "pending commit state write failed", str(exc))
        )
    return Ok(None)


class DailyConsolidationBatch:
    def __init__(
        self,
        vault: VaultAdapter,
        llm_client: LLMClient,
        *,
        light_model: str | None = None,
        pending_state_path: Path | None = None,
    ) -> None:
        self._vault = vault
        self._llm = llm_client
        self._light_model = light_model
        self._pending_state_path = pending_state_path
        self._lock = asyncio.Lock()
        self._pending_commit_paths: set[str] = (
            _load_pending_paths(pending_state_path)
            if pending_state_path is not None
            else set()
        )

    async def run(self) -> Result[ConsolidationReport, AppError]:
        async with self._lock:
            return await self._run()

    async def commit_pending(self) -> Result[ConsolidationReport, AppError]:
        """Commit paths left behind by a run that ended before its commit."""
        async with self._lock:
            if not self._pending_commit_paths:
                return Ok(ConsolidationReport(0, (), (), (), False, ""))
            if self._vault.role != VaultRole.CONSOLIDATION:
                return Err(
                    AppError(
                        "permission_denied",
                        "daily consolidation requires the consolidation role",
                    )
                )
            committed = _commit_vault(self._vault.root, self._pending_commit_paths)
            if isinstance(committed, Err):
                return committed
            self._clear_pending_state()
            return Ok(
                ConsolidationReport(
                    0, (), (), (), committed.value[0], committed.value[1]
                )
            )

    def _save_pending_state(self) -> Result[None, AppError]:
        if self._pending_state_path is None:
            return Ok(None)
        return _save_pending_paths(self._pending_state_path, self._pending_commit_paths)

    def _clear_pending_state(self) -> None:
        self._pending_commit_paths.clear()
        if self._pending_state_path is None:
            return
        try:
            self._pending_state_path.unlink(missing_ok=True)
        except OSError:
            # A stale file only costs one no-op commit retry on the next run.
            pass

    async def _run(self) -> Result[ConsolidationReport, AppError]:
        if self._vault.role != VaultRole.CONSOLIDATION:
            return Err(
                AppError(
                    "permission_denied",
                    "daily consolidation requires the consolidation role",
                )
            )

        retried = False
        retried_sha = ""
        if self._pending_commit_paths:
            committed = _commit_vault(self._vault.root, self._pending_commit_paths)
            if isinstance(committed, Err):
                return committed
            retried, retried_sha = committed.value
            self._clear_pending_state()

        inbox = self._vault.list_unmerged_inbox()
        if isinstance(inbox, Err):
            return inbox
        memory_index = self._vault.read_memory_index()
        if isinstance(memory_index, Err):
            return memory_index
        active = self._vault.list_active_memories()
        if isinstance(active, Err):
            return active

        notes = inbox.value
        if not notes:
            return Ok(ConsolidationReport(0, (), (), (), retried, retried_sha))
        if any(note.path is None for note in notes):
            return Err(AppError("vault_io_failed", "inbox note has no path"))
        inbox_names = {note.path.name for note in notes if note.path is not None}

        response = await self._llm.chat(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _render_context(memory_index.value, notes, active.value),
                },
            ],
            response_format=CONSOLIDATION_RESPONSE_FORMAT,
            model=self._light_model,
        )
        if isinstance(response, Err):
            return Err(_llm_error("consolidation request failed", response.error))
        plan = _parse_plan(response.value.content)
        if isinstance(plan, Err):
            return plan

        active_ids = {note.frontmatter.id for note in active.value}
        invalid = _validate_plan(plan.value, inbox_names, active_ids)
        if invalid is not None:
            return Err(invalid)
        all_ids = self._vault.list_all_memory_ids()
        if isinstance(all_ids, Err):
            return all_ids

        today = date.today().isoformat()
        used = all_ids.value
        root = self._vault.root
        promoted_ids: list[str] = []
        replaced_ids: list[str] = []
        run_paths: set[str] = set()
        for promotion in plan.value.promotions:
            note_id = _unique_id(today, promotion.slug, used)
            note = NoteDocument(
                frontmatter=NoteFrontMatter(
                    id=note_id,
                    type=promotion.type,
                    area=promotion.area,
                    status="active",
                    created=today,
                    replaced_by="",
                    source="daily-batch",
                ),
                body=(
                    f"# {promotion.title}\n\n"
                    f"## Why\n{promotion.why}\n\n"
                    f"## How to apply\n{promotion.how_to_apply}"
                ),
            )
            promoted = self._vault.promote_memory(note)
            if isinstance(promoted, Err):
                return promoted
            run_paths.add(_vault_relative(root, promoted.value))
            promoted_ids.append(note_id)
            if promotion.replaces_id:
                replaced = self._vault.mark_replaced(promotion.replaces_id, note_id)
                if isinstance(replaced, Err):
                    return replaced
                run_paths.add(_vault_relative(root, replaced.value))
                replaced_ids.append(promotion.replaces_id)

        regenerated = self._vault.regenerate_memory_index()
        if isinstance(regenerated, Err):
            return regenerated
        run_paths.add(_vault_relative(root, regenerated.value))

        # Persist before moving inbox files: a crash between archive and commit
        # must still leave every changed path recoverable.
        reserved_archives: set[Path] = set()
        predicted_archives: dict[str, str] = {}
        for note in notes:
            if note.path is None:
                return Err(AppError("vault_io_failed", "inbox note has no path"))
            self._pending_commit_paths.add(_vault_relative(root, note.path))
            predicted = _vault_relative(
                root, _archive_destination(root, note.path, reserved_archives)
            )
            predicted_archives[note.path.name] = predicted
            self._pending_commit_paths.add(predicted)
        self._pending_commit_paths.update(run_paths)
        saved = self._save_pending_state()
        if isinstance(saved, Err):
            return saved

        archived_files: list[str] = []
        for position, note in enumerate(notes):
            if note.path is None:
                return Err(AppError("vault_io_failed", "inbox note has no path"))
            archived = self._vault.archive_inbox_file(note.path)
            if isinstance(archived, Err):
                # A failed move never happened: drop its paths, keep the writes.
                for skipped in notes[position:]:
                    if skipped.path is None:
                        continue
                    self._pending_commit_paths.discard(
                        _vault_relative(root, skipped.path)
                    )
                    predicted = predicted_archives.get(skipped.path.name)
                    if predicted is not None:
                        self._pending_commit_paths.discard(predicted)
                adjusted = self._save_pending_state()
                if isinstance(adjusted, Err):
                    return adjusted
                return archived
            actual = _vault_relative(root, archived.value)
            predicted = predicted_archives.get(note.path.name)
            if predicted is not None:
                self._pending_commit_paths.discard(predicted)
            self._pending_commit_paths.add(actual)
            archived_files.append(actual)

        # Replace predicted destinations with the paths the moves actually used.
        saved = self._save_pending_state()
        if isinstance(saved, Err):
            return saved
        committed = _commit_vault(root, self._pending_commit_paths)
        if isinstance(committed, Err):
            return committed
        self._clear_pending_state()
        return Ok(
            ConsolidationReport(
                processed_inbox=len(notes),
                promoted_ids=tuple(promoted_ids),
                replaced_ids=tuple(replaced_ids),
                archived_files=tuple(archived_files),
                committed=committed.value[0],
                commit_sha=committed.value[1],
            )
        )
