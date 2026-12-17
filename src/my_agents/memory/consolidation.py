"""Two-stage LLM consolidation from deterministic L0 logs to the long-term index."""

import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from my_agents.memory.vault import MEMORY_INDEX_NAME, Vault, _split_frontmatter, render_frontmatter

_STATE_PATH = "memory/.consolidation_state.json"
_MAX_TOKENS_CEILING = 65536
_RAW_SUFFIXES = (".md", ".txt", ".csv")
_THOUGHT_RE = re.compile(r"<(thought|think)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FILE_HEADER_RE = re.compile(r"^\s*=== FILE: (.+?) ===\s*$")
_FILE_END_RE = re.compile(r"^\s*=== END ===\s*$")
_L2_REF_PATTERNS = (
    re.compile(r"\[\[\s*memory/l2/([^\]|#\n]+?)(?:#[^\]|\n]*)?(?:\|[^\]\n]*)?\]\]"),
    re.compile(r"`\s*memory/l2/([^`\n]+?)\s*`"),
    re.compile(r"\(\s*memory/l2/([^)\n]+?)\s*\)"),
    re.compile(r"""(?<![\w./-])memory/l2/([^\s`"'()\[\]<>]+?\.md)(?![A-Za-z0-9_.-])"""),
)

_L1_INSTRUCTIONS = """あなたは会話ログから長期記憶の素材を抽出する日本語アシスタントです。
以下の規約を必ず守ってください。
- 日本語で記述してください。
- 象徴的なユーザー発言・評価は原文引用で残してください。
- ユーザー呼称は「ユーザー」または「マスター」に統一し、「本人」などの三人称は避けてください。
- 未購入・見送り・保留・単発共有と、確定・購入済みを厳密に区別し、最新の上書き状態を正としてください。
- 重要な決定、好み、事実、未解決事項、ツールの使い方だけを簡潔な Markdown ノートにまとめてください。
- 出来事・決定・事実には必ず絶対日付（`YYYY-MM-DD`）を明記し、
  「今日」「昨日」「来週」などの相対表現は原典の YAML Frontmatter（`date` / `generated.at`）や
  ターン記録から絶対日付へ解決して記述してください。
- YAML Frontmatter はシステム側で自動付与するため、出力本文の先頭に Frontmatter を書かないでください。
- 出力は Markdown 本文のみとし、ファイル区切り記法は使わないでください。"""

_L2_INSTRUCTIONS = """あなたは L1 抽出ノート群を統合して長期記憶を維持する日本語アシスタントです。
以下の規約を必ず守ってください。
- 日本語で記述してください。
- 象徴的なユーザー発言・評価は原文引用で残してください。
- ユーザー呼称は「ユーザー」または「マスター」に統一し、「本人」などの三人称は避けてください。
- MEMORY.md は 80〜160 行程度のコンパクトなインデックスにし、各トピックから
  `memory/l2/<topic>.md` へのパスを明記してください。
- 未購入・見送り・保留・単発共有と、確定・購入済みを厳密に区別し、最新の上書き状態を正としてください。
- 出来事・決定・事実には必ず絶対日付（`YYYY-MM-DD`）を明記し、
  「今日」「昨日」「来週」などの相対表現は原典の YAML Frontmatter（`date` / `generated.at`）や
  ターン記録から絶対日付へ解決して記述してください。
- YAML Frontmatter はシステム側で自動付与するため、出力本文の先頭に Frontmatter を書かないでください。
- 出力は次のファイル区切り形式だけを使用し、MEMORY.md と memory/l2/*.md 以外のパスは出力しないでください。
=== FILE: MEMORY.md ===
...
=== END ===
=== FILE: memory/l2/<topic>.md ===
...
=== END ==="""

__all__ = ["ConsolidationReport", "DailyConsolidation"]

_LOG = logging.getLogger(__name__)


class _InvalidModelOutput(RuntimeError):
    """The model returned an unusable consolidation file set."""


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    processed_raw: tuple[str, ...] = ()
    updated_l1: tuple[str, ...] = ()
    updated_l2: tuple[str, ...] = ()
    index_updated: bool = False
    git_committed: bool = False


@dataclass(frozen=True, slots=True)
class _State:
    raw_digests: dict[str, str]
    managed_l1: dict[str, str]
    managed_l2: tuple[str, ...]


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _extract_model_max_tokens(item: Any) -> int | None:
    def get(name: str) -> Any:
        if isinstance(item, Mapping):
            return item.get(name)
        extra = getattr(item, "model_extra", None)
        if isinstance(extra, Mapping) and name in extra:
            return extra[name]
        return getattr(item, name, None)

    raw_limit = _positive_int(get("max_output_tokens")) or _positive_int(get("max_completion_tokens"))
    if raw_limit is None:
        top_provider = get("top_provider")
        if isinstance(top_provider, Mapping):
            raw_limit = _positive_int(top_provider.get("max_completion_tokens"))
    if raw_limit is None:
        return None
    context_length = _positive_int(get("context_length")) or _positive_int(get("context_window"))
    if context_length is not None and raw_limit >= context_length:
        raw_limit = max(1, context_length // 2)
    return min(raw_limit, _MAX_TOKENS_CEILING)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_thoughts(text: str) -> str:
    return _THOUGHT_RE.sub("", text).strip()


def _strip_frontmatter(text: str) -> str:
    """Remove any model-written leading YAML frontmatter before canonical OKF metadata is added."""
    stripped = text.lstrip()
    if stripped.startswith("\ufeff"):
        stripped = stripped[1:]
    parsed = _split_frontmatter(stripped)
    if parsed is None:
        return text
    _, body = parsed
    return body.lstrip("\r\n")


def _sources(rel_paths: Sequence[str]) -> list[dict[str, str]]:
    return [{"resource": f"/{quote(rel_path, safe='/')}"} for rel_path in rel_paths]


def _note(fields: dict[str, Any], body: str) -> str:
    return render_frontmatter(fields) + "\n" + body


def _check_finish_reason(result: Any) -> None:
    if getattr(result.response, "finish_reason", None) == "length":
        raise RuntimeError("consolidation model output was truncated (finish_reason=length)")


def _parse_multi_file(text: str) -> dict[str, str]:
    """Parse ``=== FILE: path ===`` blocks delimited by ``=== END ===``."""
    files: dict[str, str] = {}
    current: str | None = None
    buffer: list[str] = []
    end_count = 0

    def close() -> None:
        nonlocal current, buffer
        assert current is not None
        if current in files:
            raise _InvalidModelOutput(f"duplicate consolidation output path: {current!r}")
        files[current] = "\n".join(buffer).strip("\n")
        current = None
        buffer = []

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        header = _FILE_HEADER_RE.match(raw_line)
        if header:
            if current is not None:
                raise _InvalidModelOutput(f"unterminated consolidation output block: {current!r}")
            current = header.group(1).strip()
            continue
        if _FILE_END_RE.match(raw_line):
            end_count += 1
            if current is not None:
                close()
            continue
        if current is not None:
            buffer.append(raw_line)
    if current is not None:
        raise _InvalidModelOutput(f"unterminated consolidation output block: {current!r}")
    if end_count == 0:
        raise _InvalidModelOutput("consolidation output is missing === END ===")
    return files


def _validated_output_path(raw_path: str) -> str:
    if raw_path == MEMORY_INDEX_NAME:
        return raw_path
    if "\\" in raw_path or raw_path.startswith("/") or raw_path != raw_path.strip():
        raise _InvalidModelOutput(f"consolidation output path is not allowed: {raw_path!r}")
    path = PurePosixPath(raw_path)
    if path.as_posix() != raw_path or ".." in path.parts or "." in path.parts:
        raise _InvalidModelOutput(f"consolidation output path is not allowed: {raw_path!r}")
    parts = path.parts
    if len(parts) == 3 and parts[0] == "memory" and parts[1] == "l2" and parts[2].endswith(".md") and parts[2] != ".md":
        return raw_path
    raise _InvalidModelOutput(f"consolidation output path is not allowed: {raw_path!r}")


def _l1_relative_path(raw_rel: str) -> Path:
    inner = PurePosixPath(raw_rel).relative_to("raw")
    return Path("memory") / "l1" / f"{inner.as_posix()}.md"


def _l2_references(index_content: str) -> list[str]:
    references: list[str] = []
    seen: set[str] = set()
    for pattern in _L2_REF_PATTERNS:
        for match in pattern.finditer(index_content):
            reference = f"memory/l2/{match.group(1).strip()}"
            if not reference.endswith(".md"):
                reference = f"{reference}.md"
            if reference not in seen:
                seen.add(reference)
                references.append(reference)
    return references


def _is_valid_l1_rel_path(value: str) -> bool:
    if "\\" in value or not value.startswith("memory/l1/"):
        return False
    path = PurePosixPath(value)
    return (
        path.as_posix() == value
        and len(path.parts) >= 3
        and path.parts[0] == "memory"
        and path.parts[1] == "l1"
        and "." not in path.parts
        and ".." not in path.parts
    )


def _is_valid_l2_rel_path(value: str) -> bool:
    if "\\" in value or not value.startswith("memory/l2/"):
        return False
    path = PurePosixPath(value)
    return (
        path.as_posix() == value
        and len(path.parts) == 3
        and path.parts[0] == "memory"
        and path.parts[1] == "l2"
        and path.parts[2].endswith(".md")
        and path.parts[2] != ".md"
        and "." not in path.parts
        and ".." not in path.parts
    )


def _same_file(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _revalidate_output(parsed: dict[str, str]) -> tuple[str, dict[str, str]]:
    validated: dict[str, str] = {}
    seen_lower: set[str] = set()
    for raw_path, content in parsed.items():
        path = _validated_output_path(raw_path)
        if not content.strip():
            raise _InvalidModelOutput(f"consolidation output file is empty: {raw_path!r}")
        lowered = path.lower()
        if lowered in seen_lower:
            raise _InvalidModelOutput(f"duplicate consolidation output path: {raw_path!r}")
        seen_lower.add(lowered)
        validated[path] = content
    index_content = validated.get(MEMORY_INDEX_NAME)
    if index_content is None or not index_content.strip():
        raise _InvalidModelOutput("consolidation output is missing MEMORY.md")
    l2_paths = {path for path in validated if path != MEMORY_INDEX_NAME}
    if not l2_paths:
        raise _InvalidModelOutput("consolidation output is missing memory/l2/*.md files")
    for reference in _l2_references(index_content):
        if reference not in l2_paths:
            raise _InvalidModelOutput(f"MEMORY.md references a missing topic file: {reference!r}")
    return index_content, {path: content for path, content in validated.items() if path != MEMORY_INDEX_NAME}


class DailyConsolidation:
    """One serialized two-stage consolidation batch."""

    def __init__(
        self,
        vault: Vault,
        *,
        l1_model: Model | None = None,
        l2_model: Model | None = None,
    ) -> None:
        self._vault = vault
        self._l1_model = l1_model
        self._l2_model = l2_model
        self._lock = asyncio.Lock()

    async def run(self) -> ConsolidationReport:
        async with self._lock:
            return await self._run_once()

    def _read_state(self) -> _State:
        try:
            loaded = json.loads(self._vault.read_note(_STATE_PATH))
        except (FileNotFoundError, ValueError):
            return _State({}, {}, ())
        if not isinstance(loaded, dict):
            return _State({}, {}, ())
        raw_digests = loaded.get("raw_digests")
        managed_l1 = loaded.get("managed_l1")
        managed_l2 = loaded.get("managed_l2")
        if (
            not isinstance(raw_digests, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in raw_digests.items())
            or not isinstance(managed_l1, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in managed_l1.items())
            or not isinstance(managed_l2, list)
            or not all(isinstance(value, str) for value in managed_l2)
        ):
            return _State({}, {}, ())
        safe_managed_l1 = {key: value for key, value in managed_l1.items() if _is_valid_l1_rel_path(value)}
        safe_managed_l2 = tuple(value for value in managed_l2 if _is_valid_l2_rel_path(value))
        return _State(dict(raw_digests), safe_managed_l1, safe_managed_l2)

    def _write_state(self, digests: dict[str, str], managed_l1: dict[str, str], managed_l2: list[str]) -> None:
        self._vault.write_note(
            _STATE_PATH,
            json.dumps(
                {
                    "raw_digests": digests,
                    "managed_l1": managed_l1,
                    "managed_l2": managed_l2,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    def _memory_index_exists(self) -> bool:
        try:
            self._vault.read_note(MEMORY_INDEX_NAME)
        except FileNotFoundError:
            return False
        return True

    def _restore(self, backups: dict[str, str | None]) -> None:
        for rel_path, content in backups.items():
            try:
                if content is None:
                    self._vault.delete_note(rel_path)
                else:
                    self._vault.write_note(rel_path, content)
            except Exception:
                _LOG.warning("failed to roll back %s", rel_path, exc_info=True)

    async def _run_once(self) -> ConsolidationReport:
        if self._l1_model is None or self._l2_model is None:
            raise ValueError("consolidation requires a configured LLM model")
        generated_at = datetime.now().astimezone().isoformat(timespec="seconds")

        raw_paths = [path.as_posix() for path in self._vault.list_files("raw", suffixes=_RAW_SUFFIXES)]
        raw_texts: dict[str, str] = {}
        digests: dict[str, str] = {}
        for raw_path in raw_paths:
            text = self._vault.read_note(raw_path)
            raw_texts[raw_path] = text
            digests[raw_path] = _digest(text)

        state = self._read_state()
        changed = [raw_path for raw_path in raw_paths if state.raw_digests.get(raw_path) != digests[raw_path]]
        deleted_raw = sorted(set(state.raw_digests) - set(digests))
        if not digests and not deleted_raw:
            return ConsolidationReport()
        if not changed and not deleted_raw and self._memory_index_exists():
            return ConsolidationReport()

        catalogs: dict[int, dict[str, Any] | None] = {}

        async def resolve_settings(model: Model) -> ModelSettings | None:
            client = getattr(model, "client", None)
            model_name = getattr(model, "model_name", None)
            models_api = getattr(client, "models", None)
            list_fn = getattr(models_api, "list", None)
            if client is None or not isinstance(model_name, str) or not callable(list_fn):
                return None
            if id(client) not in catalogs:
                try:
                    page = await list_fn()
                    items = getattr(page, "data", ())
                    catalogs[id(client)] = {
                        item_id: item
                        for item in items
                        if isinstance(
                            item_id := item.get("id") if isinstance(item, Mapping) else getattr(item, "id", None),
                            str,
                        )
                    }
                except Exception:
                    _LOG.debug("failed to load model catalog", exc_info=True)
                    catalogs[id(client)] = None
            catalog = catalogs[id(client)]
            if catalog is None:
                return None
            max_tokens = _extract_model_max_tokens(catalog.get(model_name))
            return ModelSettings(max_tokens=max_tokens) if max_tokens is not None else None

        await asyncio.to_thread(self._vault.git_snapshot, "chore(memory): snapshot before consolidation")

        managed_l1 = {raw_path: path for raw_path, path in state.managed_l1.items() if raw_path in digests}

        semaphore = asyncio.Semaphore(4)

        async def build_l1(raw_path: str) -> tuple[str, str, str]:
            async with semaphore:
                agent = Agent(
                    self._l1_model,
                    instructions=_L1_INSTRUCTIONS,
                    model_settings=l1_settings,
                )
                result = await agent.run(f"=== FILE: {raw_path} ===\n{raw_texts[raw_path]}\n=== END ===")
                _check_finish_reason(result)
                content = _strip_frontmatter(_strip_thoughts(result.output))
                if not content.strip():
                    raise _InvalidModelOutput(f"consolidation model returned an empty L1 note for {raw_path!r}")
                l1_rel = _l1_relative_path(raw_path)
                formatted = _note(
                    {
                        "type": "memory_l1",
                        "generated": {"by": "my-agents:consolidation", "at": generated_at},
                        "sources": _sources([raw_path]),
                    },
                    content,
                )
                return raw_path, l1_rel.as_posix(), formatted

        new_l1: dict[str, str] = {}
        updated_l1: tuple[str, ...] = ()
        l1_settings: ModelSettings | None = None
        if changed:
            l1_settings = await resolve_settings(self._l1_model)
            tasks = [asyncio.create_task(build_l1(raw_path)) for raw_path in changed]
            try:
                built = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            updated_l1 = tuple(l1_path for _, l1_path, _ in built)
            for raw_path, l1_path, content in built:
                managed_l1[raw_path] = l1_path
                new_l1[l1_path] = content

        deleted_l1: list[str] = []
        for raw_path in deleted_raw:
            if l1_path := state.managed_l1.get(raw_path):
                deleted_l1.append(l1_path)
            managed_l1.pop(raw_path, None)

        processed_raw = tuple(sorted(set(changed) | set(deleted_raw)))
        l1_paths = sorted(Path(managed_l1[raw_path]) for raw_path in digests if raw_path in managed_l1)
        if not l1_paths:
            targets = list(dict.fromkeys([*deleted_l1, _STATE_PATH]))
            for rel_path in targets:
                resolved = self._vault._resolve(rel_path)
                if resolved.is_symlink():
                    raise ValueError("symbolic links are not allowed in the vault")
            backups = {
                rel_path: self._vault.read_note(rel_path) if self._vault._resolve(rel_path).exists() else None
                for rel_path in targets
            }
            try:
                self._write_state(digests, managed_l1, list(state.managed_l2))
                for rel_path in deleted_l1:
                    self._vault.delete_note(rel_path)
            except BaseException:
                self._restore(backups)
                raise
            git_committed = await asyncio.to_thread(self._vault.git_snapshot, "chore(memory): daily consolidation")
            return ConsolidationReport(
                processed_raw=processed_raw,
                updated_l1=updated_l1,
                git_committed=git_committed,
            )

        l1_blocks: list[str] = []
        for rel_path in l1_paths:
            rel_str = rel_path.as_posix()
            content = new_l1[rel_str] if rel_str in new_l1 else self._vault.read_note(rel_path)
            l1_blocks.append(f"=== FILE: {rel_str} ===\n{content}\n=== END ===")
        stage2_prompt = "以下の L1 抽出ノートを統合してください。\n\n" + "\n\n".join(l1_blocks)
        l2_settings = await resolve_settings(self._l2_model)
        l2_agent = Agent(
            self._l2_model,
            instructions=_L2_INSTRUCTIONS,
            model_settings=l2_settings,
        )
        l2_result = await l2_agent.run(stage2_prompt)
        _check_finish_reason(l2_result)

        parsed = _parse_multi_file(_strip_thoughts(l2_result.output))
        parsed = {path: _strip_frontmatter(content) for path, content in parsed.items()}
        index_content, validated = _revalidate_output(parsed)
        new_l2 = sorted(validated)
        new_l2_set = set(new_l2)
        stale_l2 = sorted({path for path in state.managed_l2 if path not in new_l2_set})
        l1_sources = [path.as_posix() for path in l1_paths]
        new_l2_sources = _sources(new_l2)
        l2_notes = {
            rel_path: _note(
                {
                    "type": "memory_l2",
                    "generated": {"by": "my-agents:consolidation", "at": generated_at},
                    "sources": _sources(l1_sources),
                },
                validated[rel_path],
            )
            for rel_path in new_l2
        }
        index_note = _note(
            {
                "type": "memory_index",
                "generated": {"by": "my-agents:consolidation", "at": generated_at},
                "sources": new_l2_sources,
            },
            index_content,
        )
        new_l1_keys = sorted(new_l1)

        targets = list(dict.fromkeys([MEMORY_INDEX_NAME, *new_l1_keys, *deleted_l1, *new_l2, *stale_l2, _STATE_PATH]))
        for rel_path in targets:
            resolved = self._vault._resolve(rel_path)
            if resolved.is_symlink():
                raise ValueError("symbolic links are not allowed in the vault")
        backups: dict[str, str | None] = {}
        for rel_path in targets:
            resolved = self._vault._resolve(rel_path)
            backups[rel_path] = self._vault.read_note(rel_path) if resolved.exists() else None

        existing_index = backups[MEMORY_INDEX_NAME] or ""
        parsed_existing_index = _split_frontmatter(existing_index)
        if parsed_existing_index is None:
            index_updated = True
        else:
            existing_index_meta, _ = parsed_existing_index
            index_updated = (
                _strip_frontmatter(existing_index) != index_content
                or existing_index_meta.get("type") != "memory_index"
                or existing_index_meta.get("sources") != new_l2_sources
            )
        try:
            for rel_path in new_l1_keys:
                self._vault.write_note(rel_path, new_l1[rel_path])
            for rel_path in new_l2:
                self._vault.write_note(rel_path, l2_notes[rel_path])
            if index_updated:
                self._vault.write_memory_index(index_note)
            self._write_state(digests, managed_l1, new_l2)
            new_l2_paths = [self._vault._resolve(rel_path) for rel_path in new_l2]
            for rel_path in stale_l2:
                old_path = self._vault._resolve(rel_path)
                if any(_same_file(old_path, new_path) for new_path in new_l2_paths):
                    continue
                self._vault.delete_note(rel_path)
            new_l1_paths = [self._vault._resolve(rel_path) for rel_path in new_l1_keys]
            for rel_path in deleted_l1:
                old_path = self._vault._resolve(rel_path)
                if any(_same_file(old_path, new_path) for new_path in new_l1_paths):
                    continue
                self._vault.delete_note(rel_path)
        except BaseException:
            self._restore(backups)
            raise

        git_committed = await asyncio.to_thread(self._vault.git_snapshot, "chore(memory): daily consolidation")
        return ConsolidationReport(
            processed_raw=processed_raw,
            updated_l1=updated_l1,
            updated_l2=tuple(new_l2),
            index_updated=index_updated,
            git_committed=git_committed,
        )
