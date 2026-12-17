"""Two-stage LLM consolidation from deterministic L0 logs to the long-term index."""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from my_agents.memory.vault import MEMORY_INDEX_NAME, Vault

_STATE_PATH = "memory/.consolidation_state.json"
_RAW_SUFFIXES = (".md", ".txt", ".csv")
_THOUGHT_RE = re.compile(r"<(thought|think)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FILE_HEADER_RE = re.compile(r"^\s*=== FILE: (.+?) ===\s*$")
_FILE_END_RE = re.compile(r"^\s*=== END ===\s*$")

_L1_INSTRUCTIONS = """あなたは会話ログから長期記憶の素材を抽出する日本語アシスタントです。
以下の規約を必ず守ってください。
- 日本語で記述してください。
- 象徴的なユーザー発言・評価は原文引用で残してください。
- ユーザー呼称は「ユーザー」または「マスター」に統一し、「本人」などの三人称は避けてください。
- 未購入・見送り・保留・単発共有と、確定・購入済みを厳密に区別し、最新の上書き状態を正としてください。
- 重要な決定、好み、事実、未解決事項、ツールの使い方だけを簡潔な Markdown ノートにまとめてください。
- 出力は Markdown 本文のみとし、ファイル区切り記法は使わないでください。"""

_L2_INSTRUCTIONS = """あなたは L1 抽出ノート群を統合して長期記憶を維持する日本語アシスタントです。
以下の規約を必ず守ってください。
- 日本語で記述してください。
- 象徴的なユーザー発言・評価は原文引用で残してください。
- ユーザー呼称は「ユーザー」または「マスター」に統一し、「本人」などの三人称は避けてください。
- MEMORY.md は 80〜160 行程度のコンパクトなインデックスにし、各トピックから
  `memory/l2/<topic>.md` へのパスを明記してください。
- 未購入・見送り・保留・単発共有と、確定・購入済みを厳密に区別し、最新の上書き状態を正としてください。
- 出力は次のファイル区切り形式だけを使用し、MEMORY.md と memory/l2/*.md 以外のパスは出力しないでください。
=== FILE: MEMORY.md ===
...
=== END ===
=== FILE: memory/l2/<topic>.md ===
...
=== END ==="""

__all__ = ["ConsolidationReport", "DailyConsolidation"]


class _InvalidModelOutput(ValueError, RuntimeError):
    """The model returned an unusable consolidation file set."""


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    processed_raw: tuple[str, ...] = ()
    updated_l1: tuple[str, ...] = ()
    updated_l2: tuple[str, ...] = ()
    index_updated: bool = False
    git_committed: bool = False


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_thoughts(text: str) -> str:
    return _THOUGHT_RE.sub("", text).strip()


def _check_finish_reason(result: Any) -> None:
    if getattr(result.response, "finish_reason", None) == "length":
        raise RuntimeError("consolidation model output was truncated (finish_reason=length)")


def _parse_multi_file(text: str) -> dict[str, str]:
    """Parse ``=== FILE: path ===`` blocks without letting ``=== END ===`` eat the next file."""
    files: dict[str, str] = {}
    current: str | None = None
    buffer: list[str] = []

    def close() -> None:
        nonlocal current, buffer
        if current is not None:
            files[current] = "\n".join(buffer).strip("\n")
        current = None
        buffer = []

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        header = _FILE_HEADER_RE.match(raw_line)
        if header:
            close()
            current = header.group(1).strip()
            continue
        if _FILE_END_RE.match(raw_line):
            if current is not None:
                close()
            continue
        if current is not None:
            buffer.append(raw_line)
    close()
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
    inner = Path(raw_rel).relative_to("raw").with_suffix("")
    return Path("memory") / "l1" / f"{'__'.join(inner.parts)}.md"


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

    def _read_state(self) -> dict[str, str]:
        try:
            raw = self._vault.read_note(_STATE_PATH)
            loaded = json.loads(raw)
        except (FileNotFoundError, ValueError):
            return {}
        if not isinstance(loaded, dict):
            return {}
        return {key: value for key, value in loaded.items() if isinstance(key, str) and isinstance(value, str)}

    def _memory_index_exists(self) -> bool:
        try:
            self._vault.read_note(MEMORY_INDEX_NAME)
        except FileNotFoundError:
            return False
        return True

    async def _run_once(self) -> ConsolidationReport:
        if self._l1_model is None or self._l2_model is None:
            raise ValueError("consolidation requires a configured LLM model")

        raw_paths = [path.as_posix() for path in self._vault.list_files("raw", suffixes=_RAW_SUFFIXES)]
        raw_texts: dict[str, str] = {}
        digests: dict[str, str] = {}
        for raw_path in raw_paths:
            text = self._vault.read_note(raw_path)
            raw_texts[raw_path] = text
            digests[raw_path] = _digest(text)

        state = self._read_state()
        changed = [raw_path for raw_path in raw_paths if state.get(raw_path) != digests[raw_path]]
        if not changed and self._memory_index_exists():
            return ConsolidationReport()

        committed = self._vault.git_snapshot("chore(memory): snapshot before consolidation")

        semaphore = asyncio.Semaphore(4)

        async def build_l1(raw_path: str) -> str:
            async with semaphore:
                agent = Agent(
                    self._l1_model,
                    instructions=_L1_INSTRUCTIONS,
                    model_settings=ModelSettings(max_tokens=16384),
                )
                result = await agent.run(f"=== FILE: {raw_path} ===\n{raw_texts[raw_path]}\n=== END ===")
                _check_finish_reason(result)
                l1_rel = _l1_relative_path(raw_path)
                self._vault.write_note(l1_rel, _strip_thoughts(result.output))
                return l1_rel.as_posix()

        updated_l1: tuple[str, ...] = ()
        if changed:
            tasks = [asyncio.create_task(build_l1(raw_path)) for raw_path in changed]
            try:
                updated_l1 = tuple(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

        l1_paths = self._vault.list_files("memory/l1", suffixes=(".md",))
        l1_blocks: list[str] = []
        for rel_path in l1_paths:
            content = self._vault.read_note(rel_path)
            l1_blocks.append(f"=== FILE: {rel_path.as_posix()} ===\n{content}\n=== END ===")
        stage2_prompt = "以下の L1 抽出ノートを統合してください。\n\n" + "\n\n".join(l1_blocks)
        l2_agent = Agent(
            self._l2_model,
            instructions=_L2_INSTRUCTIONS,
            model_settings=ModelSettings(max_tokens=24576),
        )
        l2_result = await l2_agent.run(stage2_prompt)
        _check_finish_reason(l2_result)

        parsed = _parse_multi_file(l2_result.output)
        validated: dict[str, str] = {}
        for raw_path, content in parsed.items():
            validated[_validated_output_path(raw_path)] = content
        index_content = validated.get(MEMORY_INDEX_NAME)
        if index_content is None or not index_content.strip():
            raise RuntimeError("consolidation output is missing MEMORY.md")

        existing_l2 = {path.as_posix() for path in self._vault.list_files("memory/l2", suffixes=(".md",))}
        new_l2 = sorted(path for path in validated if path != MEMORY_INDEX_NAME)
        for rel_path in new_l2:
            self._vault.write_note(rel_path, validated[rel_path])
        for stale in sorted(existing_l2 - set(new_l2)):
            self._vault.delete_note(stale)

        existing_index = self._vault.read_memory_index()
        index_updated = existing_index != index_content
        if index_updated:
            self._vault.write_memory_index(index_content)
        self._vault.write_note(
            _STATE_PATH,
            json.dumps(digests, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        committed = self._vault.git_snapshot("chore(memory): daily consolidation") or committed
        return ConsolidationReport(
            processed_raw=tuple(changed),
            updated_l1=updated_l1,
            updated_l2=tuple(new_l2),
            index_updated=index_updated,
            git_committed=committed,
        )
