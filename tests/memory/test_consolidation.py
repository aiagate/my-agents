"""Tests for the two-stage staged LLM consolidation batch."""

import asyncio
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from my_agents.config import Settings
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app
from my_agents.memory import DailyConsolidation, Vault

_L2_OUTPUT = """=== FILE: MEMORY.md ===
# 記憶

- トピック: `memory/l2/topic.md`
=== END ===
=== FILE: memory/l2/topic.md ===
本文トピック
=== END ===
"""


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
    assert report.updated_l1 == ("memory/l1/conversations__2025-01-01.md",)
    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert report.index_updated is True
    assert report.git_committed is False
    assert vault.read_note("memory/l1/conversations__2025-01-01.md") == "日本語のL1抽出"
    assert vault.read_note("memory/l2/topic.md") == "本文トピック"
    assert vault.read_memory_index() == "# 記憶\n\n- トピック: `memory/l2/topic.md`"
    assert l1_instructions[0].instructions is not None
    assert "日本語" in l1_instructions[0].instructions
    assert "memory/l2/" in l2_instructions[0].instructions
    saved_state = json.loads(vault.read_note("memory/.consolidation_state.json"))
    assert saved_state == {
        "raw/conversations/2025-01-01.md": hashlib.sha256("ユーザーは紅茶が好き\n".encode()).hexdigest()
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
    assert vault.read_note("memory/l1/note.md") == "L1-2"
    state = json.loads(vault.read_note("memory/.consolidation_state.json"))
    assert state["raw/note.md"] == hashlib.sha256(b"v2\n").hexdigest()


def test_stage2_removes_stale_l2_files(vault: Vault) -> None:
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "memory/l2/old.md", "old\n")
    batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT))

    report = asyncio.run(batch.run())

    assert report.updated_l2 == ("memory/l2/topic.md",)
    assert not (vault.root / "memory" / "l2" / "old.md").exists()
    assert (vault.root / "memory" / "l2" / "topic.md").is_file()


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
    assert not (vault.root / "memory" / ".consolidation_state.json").exists()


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
    assert vault.read_memory_index() == "# 記憶\n\n- トピック: `memory/l2/topic.md`"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_consolidation_creates_git_snapshots(vault: Vault) -> None:
    subprocess.run(["git", "init"], cwd=vault.root, check=True, capture_output=True)
    _write(vault, "raw/note.md", "v1\n")
    _write(vault, "MEMORY.md", "before\n")
    batch = DailyConsolidation(vault, l1_model=_model("L1"), l2_model=_model(_L2_OUTPUT))

    report = asyncio.run(batch.run())

    assert report.git_committed is True
    log = subprocess.run(
        ["git", "log", "--pretty=%s"],
        cwd=vault.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "chore(memory): daily consolidation" in log
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=vault.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""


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
        assert report["updated_l1"] == ["memory/l1/note.md"]
        assert report["updated_l2"] == ["memory/l2/topic.md"]
        assert report["index_updated"] is True
        assert "memory/l2/topic.md" in (settings.obsidian_vault_path / "MEMORY.md").read_text(encoding="utf-8")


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
