"""Tests for the two-stage staged LLM consolidation batch."""

import asyncio
import hashlib
import json
import shutil
import subprocess
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from models import ScriptedModel
from openai.types import Model as OpenAIModel
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.settings import ModelSettings

from my_agents.config import Settings
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app
from my_agents.memory import ConsolidationReport, DailyConsolidation, Vault
from my_agents.memory.consolidation import _InvalidModelOutput

_L2_OUTPUT = """=== FILE: MEMORY.md ===
# 記憶

- トピック: `memory/l2/topic.md`
=== END ===
=== FILE: memory/l2/topic.md ===
本文トピック
=== END ===
"""

_STATE_PATH = "memory/.consolidation_state.json"


def _output(*blocks: tuple[str, str]) -> str:
    return "".join(f"=== FILE: {path} ===\n{body}\n=== END ===\n" for path, body in blocks)


def _okf(text: str) -> tuple[dict[str, Any], str]:
    assert text.startswith("---\n")
    header, body = text.split("\n---\n", 1)
    metadata = yaml.safe_load(header[4:])
    assert isinstance(metadata, dict)
    return metadata, body.lstrip("\n")


def _body(text: str) -> str:
    return _okf(text)[1]


def _yaml_text(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _write(vault: Vault, rel_path: str, text: str) -> None:
    path = vault.root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _model(text: str, captured: list[Any] | None = None) -> FunctionModel:
    def respond(messages, info):
        if captured is not None:
            captured.append(info)
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(respond)


def _length_model() -> FunctionModel:
    def respond(messages, info):
        return ModelResponse(parts=[TextPart("cut")], finish_reason="length")

    return FunctionModel(respond)


class _FakeModelsApi:
    def __init__(self, items: list[Any] | None = None, *, error: Exception | None = None) -> None:
        self.items = items or []
        self.error = error
        self.calls = 0

    async def list(self) -> Any:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(data=self.items)


class _CatalogModel(FunctionModel):
    def __init__(self, function: Any, *, model_name: str, client: Any) -> None:
        super().__init__(function, model_name=model_name)
        self._client = client

    @property
    def client(self) -> Any:
        return self._client


def _catalog_model(
    text: str,
    captured: list[Any],
    *,
    model_name: str,
    client: Any,
) -> _CatalogModel:
    def respond(messages, info):
        captured.append(info)
        return ModelResponse(parts=[TextPart(text)])

    return _CatalogModel(respond, model_name=model_name, client=client)


@pytest.fixture
def vault(tmp_vault: Path) -> Vault:
    instance = Vault(tmp_vault)
    instance.ensure_initialized()
    return instance


def test_staged_l0_l1_l2_and_end_delimited_parser(vault: Vault) -> None:
    _write(vault, "raw/conversations/2025-01-01.md", "ユーザーは紅茶が好き\n")
    l1_instructions: list[Any] = []
    l2_instructions: list[Any] = []
    l1 = _model("<thought>内部思考</thought>日本語のL1抽出", l1_instructions)
    l2 = _model(_L2_OUTPUT, l2_instructions)
    batch = DailyConsolidation(vault, l1_model=l1, l2_model=l2)

    report = asyncio.run(batch.run())

    assert report.processed_raw == ("raw/conversations/2025-01-01.md",)
    assert report.updated_l1 == ("memory/l1/conversations/2025-01-01.md.md",)
    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert report.index_updated is True
    assert report.git_committed is False
    l1_meta, l1_body = _okf(vault.read_note("memory/l1/conversations/2025-01-01.md.md"))
    assert l1_body == "日本語のL1抽出"
    assert l1_meta["type"] == "memory_l1"
    assert l1_meta["generated"]["by"] == "my-agents:consolidation"
    assert datetime.fromisoformat(_yaml_text(l1_meta["generated"]["at"])).tzinfo is not None
    assert l1_meta["sources"] == [{"resource": "/raw/conversations/2025-01-01.md"}]
    l2_meta, l2_body = _okf(vault.read_note("memory/l2/topic.md"))
    assert l2_body == "本文トピック"
    assert l2_meta["type"] == "memory_l2"
    assert l2_meta["generated"]["by"] == "my-agents:consolidation"
    assert l2_meta["sources"] == [{"resource": "/memory/l1/conversations/2025-01-01.md.md"}]
    index_meta, index_body = _okf(vault.read_memory_index())
    assert index_body == "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    assert index_meta["type"] == "memory_index"
    assert index_meta["generated"]["by"] == "my-agents:consolidation"
    assert index_meta["sources"] == [{"resource": "/memory/l2/topic.md"}]
    assert l1_instructions[0].instructions is not None
    assert l2_instructions[0].instructions is not None
    assert "日本語" in l1_instructions[0].instructions
    assert "memory/l2/" in l2_instructions[0].instructions
    for instructions in (l1_instructions[0].instructions, l2_instructions[0].instructions):
        assert "絶対日付" in instructions
        assert "YYYY-MM-DD" in instructions
        assert "Frontmatter" in instructions
    saved_state = json.loads(vault.read_note(_STATE_PATH))
    assert saved_state == {
        "raw_digests": {
            "raw/conversations/2025-01-01.md": hashlib.sha256("ユーザーは紅茶が好き\n".encode()).hexdigest()
        },
        "managed_l1": {
            "raw/conversations/2025-01-01.md": "memory/l1/conversations/2025-01-01.md.md",
        },
        "managed_l2": ["memory/l2/topic.md"],
    }


def test_unchanged_raw_skips_llm_when_index_exists(vault: Vault) -> None:
    _write(vault, "raw/note.md", "same\n")
    calls = 0

    def respond(messages, info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(_L2_OUTPUT if calls > 1 else "L1")])

    model = FunctionModel(respond)
    batch = DailyConsolidation(vault, l1_model=model, l2_model=model)
    first = asyncio.run(batch.run())
    assert first.processed_raw == ("raw/note.md",)
    calls_before = calls

    second = asyncio.run(batch.run())

    assert second.processed_raw == ()
    assert second.updated_l1 == ()
    assert second.updated_l2 == ()
    assert second.index_updated is False
    assert second.git_committed is False
    assert calls == calls_before


def test_changed_raw_is_reprocessed_and_state_updates(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    l1_calls: list[str] = []

    def l1_respond(messages, info):
        l1_calls.append(str(messages))
        return ModelResponse(parts=[TextPart(f"L1-{len(l1_calls)}")])

    batch = DailyConsolidation(
        vault,
        l1_model=FunctionModel(l1_respond),
        l2_model=_model(_L2_OUTPUT),
    )
    asyncio.run(batch.run())
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(batch.run())

    assert report.processed_raw == ("raw/note.md",)
    assert _body(vault.read_note("memory/l1/note.md.md")) == "L1-2"
    state = json.loads(vault.read_note(_STATE_PATH))
    assert state["raw_digests"]["raw/note.md"] == hashlib.sha256(b"v2\n").hexdigest()
    assert state["managed_l1"]["raw/note.md"] == "memory/l1/note.md.md"


def test_stage2_removes_previously_managed_stale_l2_files(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first = DailyConsolidation(
        vault,
        l1_model=_model("L1"),
        l2_model=_model(
            _output(
                ("MEMORY.md", "- `memory/l2/old.md`"),
                ("memory/l2/old.md", "old"),
            )
        ),
    )
    asyncio.run(first.run())
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert not (vault.root / "memory" / "l2" / "old.md").exists()
    assert (vault.root / "memory" / "l2" / "topic.md").is_file()


def test_stage2_leaves_manual_l2_files_and_subdirectories(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "memory/l2/manual.md", "manual\n")
    _write(vault, "memory/l2/sub/nested.md", "nested\n")
    batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT))

    asyncio.run(batch.run())
    _write(vault, "raw/note.md", "v2\n")
    asyncio.run(batch.run())

    assert vault.read_note("memory/l2/manual.md") == "manual\n"
    assert vault.read_note("memory/l2/sub/nested.md") == "nested\n"
    assert _body(vault.read_note("memory/l2/topic.md")) == "本文トピック"


def test_stage2_rejects_other_paths_and_traversal_without_overwriting(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "MEMORY.md", "existing\n")
    for bad_path in ("notes/evil.md", "../evil.md", "memory/l1/evil.md", "/tmp/evil.md"):
        output = f"""=== FILE: MEMORY.md ===
new
=== END ===
=== FILE: {bad_path} ===
evil
=== END ===
"""
        batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(output))
        with pytest.raises((ValueError, RuntimeError)):
            asyncio.run(batch.run())
        assert vault.read_memory_index() == "existing\n"
        assert not (vault.root / "notes" / "evil.md").exists()


@pytest.mark.parametrize(
    "bad_output",
    [
        "no file markers here",
        "=== FILE: MEMORY.md ===\n# new\n=== FILE: memory/l2/topic.md ===\nbody\n",
        "=== FILE: MEMORY.md ===\n# new\n=== END ===\n=== FILE: memory/l2/topic.md ===\nbody\n",
        _output(("MEMORY.md", "# new")),
        _output(("MEMORY.md", ""), ("memory/l2/topic.md", "body")),
        _output(("MEMORY.md", "- `memory/l2/topic.md`"), ("memory/l2/topic.md", " \n")),
        _output(("MEMORY.md", "- `memory/l2/missing.md`"), ("memory/l2/topic.md", "body")),
        _output(("MEMORY.md", "- `memory/l2/missing file.md`"), ("memory/l2/topic.md", "body")),
        _output(("MEMORY.md", "- (memory/l2/missing file.md)"), ("memory/l2/topic.md", "body")),
        _output(("MEMORY.md", "- [[memory/l2/missing]]"), ("memory/l2/topic.md", "body")),
        _output(("MEMORY.md", "- [[memory/l2/missing file]]"), ("memory/l2/topic.md", "body")),
        _output(
            ("MEMORY.md", "- `memory/l2/topic.md`"),
            ("memory/l2/Topic.md", "one"),
            ("memory/l2/topic.md", "two"),
        ),
        _output(("MEMORY.md", "first")) + _output(("MEMORY.md", "second")),
    ],
)
def test_stage2_rejects_incomplete_or_invalid_output_without_touching_existing_l2(
    vault: Vault, bad_output: str
) -> None:
    _write(vault, "raw/note.md", "v1\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    _write(vault, "raw/note.md", "v2\n")
    before_index = vault.read_memory_index()
    before_l2 = vault.read_note("memory/l2/topic.md")
    before_state = vault.read_note(_STATE_PATH)

    with pytest.raises(RuntimeError):
        asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(bad_output)).run())

    assert vault.read_memory_index() == before_index
    assert vault.read_note("memory/l2/topic.md") == before_l2
    assert vault.read_note(_STATE_PATH) == before_state


def test_stage2_strips_thoughts_before_parsing(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    output = f"<thought>秘密の思考</thought>\n{_L2_OUTPUT}\n<thought>末尾</thought>"

    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(output)).run())

    assert _body(vault.read_memory_index()) == "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    assert "秘密の思考" not in vault.read_note("memory/l2/topic.md")
    assert "末尾" not in vault.read_note("MEMORY.md")


def test_stage1_rejects_empty_output_after_thought_stripping(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    l2_calls: list[Any] = []
    batch = DailyConsolidation(
        vault, l1_model=_model("<thought>only thought</thought>"), l2_model=_model("unused", l2_calls)
    )

    with pytest.raises(RuntimeError, match="empty L1"):
        asyncio.run(batch.run())

    assert not l2_calls
    assert not (vault.root / "memory" / "l1").exists()


@pytest.mark.parametrize("stage", ["l1", "l2"])
def test_finish_reason_length_aborts_without_corrupting_memory(vault: Vault, stage: str) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "MEMORY.md", "existing\n")
    batch = DailyConsolidation(
        vault,
        l1_model=_length_model() if stage == "l1" else _model("L1"),
        l2_model=_length_model() if stage == "l2" else _model(_L2_OUTPUT),
    )

    with pytest.raises(RuntimeError, match="finish_reason=length"):
        asyncio.run(batch.run())

    assert vault.read_memory_index() == "existing\n"
    assert not (vault.root / _STATE_PATH).exists()


def test_stage2_missing_memory_index_keeps_existing(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "MEMORY.md", "existing\n")
    output = """=== FILE: memory/l2/topic.md ===
body
=== END ===
"""
    batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(output))

    with pytest.raises(RuntimeError, match="MEMORY.md"):
        asyncio.run(batch.run())

    assert vault.read_memory_index() == "existing\n"
    assert not (vault.root / "memory" / "l2" / "topic.md").exists()


def test_missing_memory_index_runs_stage2_even_without_new_raw(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    (vault.root / "MEMORY.md").unlink()

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("unused"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.processed_raw == ()
    assert report.index_updated is True
    assert _body(vault.read_memory_index()) == "# 記憶\n\n- トピック: `memory/l2/topic.md`"


def test_stage2_case_only_l2_change_does_not_delete_new_file(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(("MEMORY.md", "- `memory/l2/Topic.md`"), ("memory/l2/Topic.md", "old"))
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    _write(vault, "raw/note.md", "v2\n")
    second_output = _output(("MEMORY.md", "- `memory/l2/topic.md`"), ("memory/l2/topic.md", "new"))

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(second_output)).run())

    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert _body(vault.read_note("memory/l2/topic.md")) == "new"


def test_stage2_symlink_index_blocks_all_memory_writes(vault: Vault, tmp_path: Path) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(("MEMORY.md", "- `memory/l2/old.md`"), ("memory/l2/old.md", "old"))
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    before_state = vault.read_note(_STATE_PATH)
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (vault.root / "MEMORY.md").unlink()
    (vault.root / "MEMORY.md").symlink_to(outside)
    _write(vault, "raw/note.md", "v2\n")

    with pytest.raises(ValueError, match="symbolic links"):
        asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert _body(vault.read_note("memory/l2/old.md")) == "old"
    assert not (vault.root / "memory" / "l2" / "topic.md").exists()
    assert vault.read_note(_STATE_PATH) == before_state
    assert outside.read_text(encoding="utf-8") == "outside\n"


def test_stage2_rolls_back_memory_on_mid_write_failure(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(("MEMORY.md", "- `memory/l2/old.md`"), ("memory/l2/old.md", "old"))
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    before_index = vault.read_memory_index()
    before_state = vault.read_note(_STATE_PATH)
    _write(vault, "raw/note.md", "v2\n")
    original_write = vault.write_note
    failed = False

    def flaky_write(rel_path: str | Path, content: str) -> Path:
        nonlocal failed
        if str(rel_path) == _STATE_PATH and not failed:
            failed = True
            raise OSError("disk full")
        return original_write(rel_path, content)

    monkeypatch.setattr(vault, "write_note", flaky_write)

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert vault.read_memory_index() == before_index
    assert _body(vault.read_note("memory/l2/old.md")) == "old"
    assert not (vault.root / "memory" / "l2" / "topic.md").exists()
    assert vault.read_note(_STATE_PATH) == before_state


def test_empty_vault_is_noop_without_calling_llm(vault: Vault) -> None:
    calls = 0

    def respond(messages, info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart("unexpected")])

    model = FunctionModel(respond)
    report = asyncio.run(DailyConsolidation(vault, l1_model=model, l2_model=model).run())

    assert report == ConsolidationReport()
    assert calls == 0
    assert not (vault.root / _STATE_PATH).exists()


def test_deleted_raw_removes_managed_l1_and_skips_stage2_when_no_l1_left(vault: Vault) -> None:
    _write(vault, "raw/old.md", "old\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    assert (vault.root / "memory" / "l1" / "old.md.md").is_file()
    (vault.root / "raw" / "old.md").unlink()
    calls = 0

    def respond(messages, info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart("unexpected")])

    model = FunctionModel(respond)
    report = asyncio.run(DailyConsolidation(vault, l1_model=model, l2_model=model).run())

    assert report.processed_raw == ("raw/old.md",)
    assert report.updated_l1 == ()
    assert report.updated_l2 == ()
    assert report.index_updated is False
    assert calls == 0
    assert not (vault.root / "memory" / "l1" / "old.md.md").exists()
    state = json.loads(vault.read_note(_STATE_PATH))
    assert state["raw_digests"] == {}
    assert state["managed_l1"] == {}
    assert state["managed_l2"] == ["memory/l2/topic.md"]
    assert _body(vault.read_memory_index()) == "# 記憶\n\n- トピック: `memory/l2/topic.md`"

    again = asyncio.run(DailyConsolidation(vault, l1_model=model, l2_model=model).run())
    assert again == ConsolidationReport()
    assert calls == 0


def test_deleted_raw_with_remaining_l1_runs_stage2(vault: Vault) -> None:
    _write(vault, "raw/a.md", "a\n")
    _write(vault, "raw/b.md", "b\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    (vault.root / "raw" / "a.md").unlink()
    l1_calls = 0
    l2_calls: list[Any] = []

    def l1_respond(messages, info):
        nonlocal l1_calls
        l1_calls += 1
        return ModelResponse(parts=[TextPart("unexpected")])

    report = asyncio.run(
        DailyConsolidation(
            vault,
            l1_model=FunctionModel(l1_respond),
            l2_model=_model(_L2_OUTPUT, l2_calls),
        ).run()
    )

    assert report.processed_raw == ("raw/a.md",)
    assert l1_calls == 0
    assert len(l2_calls) == 1
    assert not (vault.root / "memory" / "l1" / "a.md.md").exists()
    assert (vault.root / "memory" / "l1" / "b.md.md").is_file()
    state = json.loads(vault.read_note(_STATE_PATH))
    assert set(state["raw_digests"]) == {"raw/b.md"}
    assert state["managed_l1"] == {"raw/b.md": "memory/l1/b.md.md"}


def test_l1_mapping_is_injective_for_colliding_raw_paths(vault: Vault) -> None:
    _write(vault, "raw/a/b.md", "one\n")
    _write(vault, "raw/a/b.csv", "two\n")
    _write(vault, "raw/a__b.txt", "three\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.updated_l1 == (
        "memory/l1/a/b.csv.md",
        "memory/l1/a/b.md.md",
        "memory/l1/a__b.txt.md",
    )
    assert len(set(report.updated_l1)) == 3
    for rel_path in report.updated_l1:
        assert _body(vault.read_note(rel_path)) == "L1"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_consolidation_creates_git_snapshots(tmp_vault: Path, tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "state" / "vault_snapshots.git"
    vault = Vault(tmp_vault, snapshot_git_dir=snapshot_dir)
    vault.ensure_initialized()
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "MEMORY.md", "before\n")
    batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT))

    report = asyncio.run(batch.run())

    assert report.git_committed is True
    log = subprocess.run(
        ["git", f"--git-dir={snapshot_dir}", "log", "--pretty=%s"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "chore(memory): snapshot before consolidation" in log
    assert "chore(memory): daily consolidation" in log
    status = subprocess.run(
        ["git", f"--git-dir={snapshot_dir}", f"--work-tree={tmp_vault}", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""
    assert not (tmp_vault / ".git").exists()


def test_post_snapshot_failure_keeps_git_committed_false(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(vault, "raw/note.md", "v1\n")
    messages: list[str] = []

    def snapshot(message: str) -> bool:
        messages.append(message)
        return "before" in message

    monkeypatch.setattr(vault, "git_snapshot", snapshot)

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.git_committed is False
    assert [message for message in messages if "before" in message]
    assert [message for message in messages if "daily consolidation" in message]


def test_git_snapshot_runs_in_worker_thread(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(vault, "raw/note.md", "v1\n")
    main_thread = threading.get_ident()
    threads: list[int] = []

    def snapshot(message: str) -> bool:
        threads.append(threading.get_ident())
        return False

    monkeypatch.setattr(vault, "git_snapshot", snapshot)

    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())

    assert len(threads) == 2
    assert all(thread_id != main_thread for thread_id in threads)


def test_invalid_model_output_is_single_runtime_error() -> None:
    assert _InvalidModelOutput.__bases__ == (RuntimeError,)


@pytest.mark.anyio
async def test_missing_model_raises_value_error(vault: Vault) -> None:
    with pytest.raises(ValueError, match="consolidation requires a configured LLM model"):
        await DailyConsolidation(vault).run()
    with pytest.raises(ValueError, match="consolidation requires a configured LLM model"):
        await DailyConsolidation(vault, l1_model=_model("L1")).run()


@pytest.mark.anyio
async def test_concurrent_runs_are_serialized(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    calls = 0

    def respond(messages, info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(_L2_OUTPUT if calls % 2 == 0 else "L1")])

    model = FunctionModel(respond)
    batch = DailyConsolidation(vault, l1_model=model, l2_model=model)

    first, second = await asyncio.gather(batch.run(), batch.run())

    assert first.processed_raw == ("raw/note.md",)
    assert second.processed_raw == ()
    assert calls == 2


def test_manual_endpoint_and_daily_job(tmp_path: Path) -> None:
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "agents.db",
    )
    raw = settings.obsidian_vault_path / "raw"
    raw.mkdir(parents=True)
    (raw / "note.md").write_text("ユーザーのメモ\n", encoding="utf-8")
    app = create_app(
        settings,
        llm=ScriptedModel([ModelResponse(parts=[TextPart("acknowledged")])]),
        consolidation_l1_llm=_model("L1"),
        consolidation_l2_llm=_model(_L2_OUTPUT),
        bash_sandbox=BashSandbox(settings.workspace_path),
    )

    with TestClient(app) as client:
        assert "daily_consolidation" in {job.id for job in app.state.scheduler.list_jobs()}
        response = client.post("/api/consolidation/run")

        assert response.status_code == 200
        report: dict[str, Any] = response.json()
        assert report["processed_raw"] == ["raw/note.md"]
        assert report["updated_l1"] == ["memory/l1/note.md.md"]
        assert report["updated_l2"] == ["memory/l2/topic.md"]
        assert report["index_updated"] is True
        assert "memory/l2/topic.md" in (settings.obsidian_vault_path / "MEMORY.md").read_text(encoding="utf-8")
        assert (settings.db_path.parent / "vault_snapshots.git").is_dir()


def test_unconfigured_manual_endpoint_returns_500_but_builtin_job_exists(tmp_path: Path) -> None:
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "agents.db",
    )
    app = create_app(settings, bash_sandbox=BashSandbox(settings.workspace_path))

    with TestClient(app) as client:
        assert "daily_consolidation" in {job.id for job in app.state.scheduler.list_jobs(builtin=True)}
        response = client.post("/api/consolidation/run")

    assert response.status_code == 500
    assert response.json()["code"] == "consolidation_failed"


def test_stage2_accepts_matching_l2_refs_with_spaces_and_wikilinks(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    output = _output(
        ("MEMORY.md", "- `memory/l2/topic file.md`\n- [[memory/l2/topic file]]"),
        ("memory/l2/topic file.md", "body"),
    )

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(output)).run())

    assert report.updated_l2 == ("memory/l2/topic file.md",)
    assert _body(vault.read_note("memory/l2/topic file.md")) == "body"


def test_state_validation_ignores_out_of_scope_paths_and_never_deletes_user(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "USER.md", "user content\n")
    _write(vault, "memory/l2/old.md", "old\n")
    _write(vault, "memory/l2/sub/evil.md", "keep me\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    state = json.loads(vault.read_note(_STATE_PATH))
    state["managed_l1"] = {"raw/note.md": "USER.md"}
    state["managed_l2"] = [
        "USER.md",
        "memory/l2/../USER.md",
        "memory/l2/sub/evil.md",
        "memory/l2/old.md",
        "memory/l2/topic.md",
    ]
    _write(vault, _STATE_PATH, json.dumps(state))
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert vault.read_note("USER.md") == "user content\n"
    assert vault.read_note("memory/l2/sub/evil.md") == "keep me\n"
    assert not (vault.root / "memory" / "l2" / "old.md").exists()
    assert json.loads(vault.read_note(_STATE_PATH))["managed_l2"] == ["memory/l2/topic.md"]


def test_state_validation_ignores_unsafe_managed_l1_on_deleted_raw(vault: Vault) -> None:
    _write(vault, "USER.md", "user content\n")
    _write(vault, "memory/l1/safe.md", "safe\n")
    _write(
        vault,
        _STATE_PATH,
        json.dumps(
            {
                "raw_digests": {"raw/old.md": "digest"},
                "managed_l1": {"raw/old.md": "USER.md"},
                "managed_l2": [],
            }
        ),
    )

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("unused"), l2_model=_model("unused")).run())

    assert report.processed_raw == ("raw/old.md",)
    assert vault.read_note("USER.md") == "user content\n"
    assert vault.read_note("memory/l1/safe.md") == "safe\n"


def test_stage2_publish_order_writes_before_deleting_stale_l2(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(("MEMORY.md", "- `memory/l2/old.md`"), ("memory/l2/old.md", "old"))
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    _write(vault, "raw/note.md", "v2\n")
    operations: list[tuple[str, str]] = []
    original_write = vault.write_note
    original_delete = vault.delete_note

    def spy_write(rel_path: str | Path, content: str) -> Path:
        operations.append(("write", str(rel_path)))
        return original_write(rel_path, content)

    def spy_delete(rel_path: str | Path) -> None:
        operations.append(("delete", str(rel_path)))
        return original_delete(rel_path)

    monkeypatch.setattr(vault, "write_note", spy_write)
    monkeypatch.setattr(vault, "delete_note", spy_delete)

    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    order = [
        operations.index(("write", "memory/l2/topic.md")),
        operations.index(("write", "MEMORY.md")),
        operations.index(("write", _STATE_PATH)),
        operations.index(("delete", "memory/l2/old.md")),
    ]
    assert order == sorted(order)


def test_stage2_index_write_failure_keeps_stale_l2_before_rollback(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(("MEMORY.md", "- `memory/l2/old.md`"), ("memory/l2/old.md", "old"))
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    _write(vault, "raw/note.md", "v2\n")
    deleted: list[str] = []
    original_delete = vault.delete_note

    def spy_delete(rel_path: str | Path) -> None:
        deleted.append(str(rel_path))
        return original_delete(rel_path)

    def fail_index(content: str) -> Path:
        assert (vault.root / "memory" / "l2" / "old.md").is_file()
        raise OSError("disk full")

    monkeypatch.setattr(vault, "delete_note", spy_delete)
    monkeypatch.setattr(vault, "write_memory_index", fail_index)

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert "memory/l2/old.md" not in deleted
    assert _body(vault.read_note("memory/l2/old.md")) == "old"
    assert not (vault.root / "memory" / "l2" / "topic.md").exists()


def test_stage2_failure_leaves_l1_untouched_and_restorable(vault: Vault) -> None:
    _write(vault, "raw/a.md", "v1\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-A-v1"), l2_model=_model(_L2_OUTPUT)).run())
    assert _body(vault.read_note("memory/l1/a.md.md")) == "L1-A-v1"

    # Mutate raw/a.md, fail in Stage 2, then revert raw/a.md to v1: L1 must stay L1-A-v1.
    _write(vault, "raw/a.md", "v2-bad\n")
    with pytest.raises(RuntimeError):
        asyncio.run(
            DailyConsolidation(
                vault,
                l1_model=_model("L1-A-v2-bad"),
                l2_model=_model("not a valid multi-file output"),
            ).run()
        )
    assert _body(vault.read_note("memory/l1/a.md.md")) == "L1-A-v1"

    _write(vault, "raw/a.md", "v1\n")
    _write(vault, "raw/b.md", "b1\n")
    stage2_prompts: list[str] = []

    def respond(messages, info):
        stage2_prompts.append(str(messages))
        return ModelResponse(parts=[TextPart(_L2_OUTPUT)])

    report = asyncio.run(
        DailyConsolidation(
            vault,
            l1_model=_model("L1-B"),
            l2_model=FunctionModel(respond),
        ).run()
    )
    assert report.updated_l1 == ("memory/l1/b.md.md",)
    assert "L1-A-v1" in stage2_prompts[0]
    assert "L1-A-v2-bad" not in stage2_prompts[0]

    # Delete raw/a.md, fail in Stage 2, then restore raw/a.md: L1-A-v1 must still exist.
    (vault.root / "raw" / "a.md").unlink()
    with pytest.raises(RuntimeError):
        asyncio.run(
            DailyConsolidation(
                vault,
                l1_model=_model("unused"),
                l2_model=_model("not a valid multi-file output"),
            ).run()
        )
    assert _body(vault.read_note("memory/l1/a.md.md")) == "L1-A-v1"


def test_llm_supplied_frontmatter_is_replaced_with_single_canonical_okf_block(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    l1_output = (
        "---\ntype: memory_l1\ngenerated:\n  by: model\n  at: 1999-01-01T00:00:00Z\nextra: model\n---\n\n# L1\n本文"
    )
    l2_output = _output(
        (
            "MEMORY.md",
            "---\ntype: memory_index\ngenerated:\n  by: model\n---\n\n# 記憶\n\n- `memory/l2/topic.md`",
        ),
        ("memory/l2/topic.md", "---\ntype: memory_l2\nextra: model\n---\n\n本文トピック"),
    )

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model(l1_output), l2_model=_model(l2_output)).run())

    assert report.updated_l1 == ("memory/l1/note.md.md",)
    expected = {
        "memory/l1/note.md.md": ("memory_l1", "# L1\n本文", [{"resource": "/raw/note.md"}]),
        "memory/l2/topic.md": ("memory_l2", "本文トピック", [{"resource": "/memory/l1/note.md.md"}]),
        "MEMORY.md": ("memory_index", "# 記憶\n\n- `memory/l2/topic.md`", [{"resource": "/memory/l2/topic.md"}]),
    }
    for path, (note_type, body, sources) in expected.items():
        text = vault.read_note(path)
        meta, actual_body = _okf(text)
        assert text.startswith(f"---\ntype: {note_type}\n")
        assert text.count("\n---\n") == 1
        assert meta["type"] == note_type
        assert meta["generated"]["by"] == "my-agents:consolidation"
        assert "extra" not in meta
        assert actual_body == body
        assert meta["sources"] == sources


def test_stage2_index_updated_ignores_generated_at_only_difference(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(vault, "raw/note.md", "v1\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v1"), l2_model=_model(_L2_OUTPUT)).run())
    before_index = vault.read_memory_index()

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2099, 1, 1, tzinfo=UTC)

    monkeypatch.setattr("my_agents.memory.consolidation.datetime", FixedDatetime)
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.updated_l1 == ("memory/l1/note.md.md",)
    assert report.index_updated is False
    assert vault.read_memory_index() == before_index


def test_okf_sources_encode_reserved_characters_in_resource_paths(vault: Vault) -> None:
    _write(vault, "raw/note file #1.md", "v1\n")
    output = _output(
        ("MEMORY.md", "- `memory/l2/topic file%1.md`"),
        ("memory/l2/topic file%1.md", "body"),
    )

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(output)).run())

    assert report.updated_l1 == ("memory/l1/note file #1.md.md",)
    l1_meta, _ = _okf(vault.read_note("memory/l1/note file #1.md.md"))
    assert l1_meta["sources"] == [{"resource": "/raw/note%20file%20%231.md"}]
    l2_meta, _ = _okf(vault.read_note("memory/l2/topic file%1.md"))
    assert l2_meta["sources"] == [{"resource": "/memory/l1/note%20file%20%231.md.md"}]
    index_meta, _ = _okf(vault.read_memory_index())
    assert index_meta["sources"] == [{"resource": "/memory/l2/topic%20file%251.md"}]


def test_model_output_horizontal_rule_is_not_stripped_as_frontmatter(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    l1_body = "---\n# 決定\n申請済み\n---\n後半"
    l2_body = "---\n# 見出し\n申請済み\n---\n後半"
    output = _output(
        ("MEMORY.md", l2_body + "\n\n- `memory/l2/topic.md`"),
        ("memory/l2/topic.md", l2_body),
    )

    asyncio.run(DailyConsolidation(vault, l1_model=_model(l1_body), l2_model=_model(output)).run())

    assert _body(vault.read_note("memory/l1/note.md.md")) == l1_body
    assert _body(vault.read_note("memory/l2/topic.md")) == l2_body
    assert _body(vault.read_memory_index()) == l2_body + "\n\n- `memory/l2/topic.md`"


def test_index_updated_when_l2_list_shrinks_with_identical_body(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    first_output = _output(
        ("MEMORY.md", "# 記憶\n\n- トピック: `memory/l2/topic.md`"),
        ("memory/l2/topic.md", "topic"),
        ("memory/l2/extra.md", "extra"),
    )
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(first_output)).run())
    first_meta, _ = _okf(vault.read_memory_index())
    assert first_meta["sources"] == [
        {"resource": "/memory/l2/extra.md"},
        {"resource": "/memory/l2/topic.md"},
    ]
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.index_updated is True
    meta, body = _okf(vault.read_memory_index())
    assert body == "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    assert meta["sources"] == [{"resource": "/memory/l2/topic.md"}]
    assert not (vault.root / "memory" / "l2" / "extra.md").exists()


def test_index_updated_when_frontmatter_is_missing_but_body_matches(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    index_body = "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    _write(vault, "MEMORY.md", index_body)

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.index_updated is True
    meta, body = _okf(vault.read_memory_index())
    assert body == index_body
    assert meta["type"] == "memory_index"
    assert meta["sources"] == [{"resource": "/memory/l2/topic.md"}]


def test_index_updated_when_type_changes_with_identical_body_and_sources(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    asyncio.run(DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT)).run())
    existing = vault.read_memory_index()
    _write(vault, "MEMORY.md", existing.replace("type: memory_index\n", "type: memory_l2\n", 1))
    _write(vault, "raw/note.md", "v2\n")

    report = asyncio.run(DailyConsolidation(vault, l1_model=_model("L1-v2"), l2_model=_model(_L2_OUTPUT)).run())

    assert report.index_updated is True
    meta, body = _okf(vault.read_memory_index())
    assert body == "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    assert meta["type"] == "memory_index"


def test_consolidation_resolves_max_tokens_once_for_shared_client(vault: Vault) -> None:
    _write(vault, "raw/a.md", "a\n")
    _write(vault, "raw/b.md", "b\n")
    models_api = _FakeModelsApi(
        [
            OpenAIModel.model_validate(
                {
                    "id": "muse-ember-1.1",
                    "object": "model",
                    "created": 0,
                    "owned_by": "test",
                    "max_output_tokens": 270000,
                    "context_length": 1048576,
                }
            )
        ]
    )
    client = SimpleNamespace(models=models_api)
    l1_captured: list[Any] = []
    l2_captured: list[Any] = []
    batch = DailyConsolidation(
        vault,
        l1_model=_catalog_model("L1", l1_captured, model_name="muse-ember-1.1", client=client),
        l2_model=_catalog_model(_L2_OUTPUT, l2_captured, model_name="muse-ember-1.1", client=client),
    )

    report = asyncio.run(batch.run())

    assert report.updated_l1 == ("memory/l1/a.md.md", "memory/l1/b.md.md")
    assert models_api.calls == 1
    assert [info.model_settings for info in l1_captured] == [ModelSettings(max_tokens=65536)] * 2
    assert l2_captured[0].model_settings == ModelSettings(max_tokens=65536)

    second = asyncio.run(batch.run())

    assert second.processed_raw == ()
    assert models_api.calls == 1


def test_consolidation_respects_model_output_limit_below_ceiling(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    models_api = _FakeModelsApi([SimpleNamespace(id="gemma-4-31b-it", max_output_tokens=32768, context_length=262144)])
    client = SimpleNamespace(models=models_api)
    l1_captured: list[Any] = []
    l2_captured: list[Any] = []

    report = asyncio.run(
        DailyConsolidation(
            vault,
            l1_model=_catalog_model("L1", l1_captured, model_name="gemma-4-31b-it", client=client),
            l2_model=_catalog_model(_L2_OUTPUT, l2_captured, model_name="gemma-4-31b-it", client=client),
        ).run()
    )

    assert report.updated_l1 == ("memory/l1/note.md.md",)
    assert l1_captured[0].model_settings == ModelSettings(max_tokens=32768)
    assert l2_captured[0].model_settings == ModelSettings(max_tokens=32768)


@pytest.mark.parametrize(
    "item",
    [
        SimpleNamespace(id="strict", max_output_tokens=32768, context_length=32768),
        SimpleNamespace(id="strict", top_provider={"max_completion_tokens": 16384}),
    ],
)
def test_consolidation_clamps_context_bound_and_reads_top_provider(vault: Vault, item: Any) -> None:
    _write(vault, "raw/note.md", "v1\n")
    client = SimpleNamespace(models=_FakeModelsApi([item]))
    l1_captured: list[Any] = []
    l2_captured: list[Any] = []

    report = asyncio.run(
        DailyConsolidation(
            vault,
            l1_model=_catalog_model("L1", l1_captured, model_name="strict", client=client),
            l2_model=_catalog_model(_L2_OUTPUT, l2_captured, model_name="strict", client=client),
        ).run()
    )

    assert report.updated_l1 == ("memory/l1/note.md.md",)
    assert l1_captured[0].model_settings == ModelSettings(max_tokens=16384)
    assert l2_captured[0].model_settings == ModelSettings(max_tokens=16384)


@pytest.mark.parametrize(
    "models_api",
    [
        _FakeModelsApi(error=RuntimeError("catalog unavailable")),
        _FakeModelsApi([SimpleNamespace(id="plain")]),
    ],
)
def test_consolidation_omits_max_tokens_when_catalog_unavailable(vault: Vault, models_api: _FakeModelsApi) -> None:
    _write(vault, "raw/note.md", "v1\n")
    client = SimpleNamespace(models=models_api)
    l1_captured: list[Any] = []
    l2_captured: list[Any] = []

    report = asyncio.run(
        DailyConsolidation(
            vault,
            l1_model=_catalog_model("L1", l1_captured, model_name="plain", client=client),
            l2_model=_catalog_model(_L2_OUTPUT, l2_captured, model_name="plain", client=client),
        ).run()
    )

    assert report.updated_l1 == ("memory/l1/note.md.md",)
    assert l1_captured[0].model_settings is None
    assert l2_captured[0].model_settings is None
