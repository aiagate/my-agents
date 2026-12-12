"""Tests for the deterministic daily consolidation batch."""

import asyncio
import hashlib
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.llm import LLMResponse
from my_agents.main import create_app
from my_agents.memory import DailyConsolidation, Vault, VaultRole
from my_agents.sandbox import BashSandbox

_RULE_NOTE = """---
id: 2025-01-01-testing-rule
type: rule
area: testing
status: unmerged
created: 2025-01-01
---
# Test rule

## Why
Because.

## How to apply
Always.
"""


class FakeLLM:
    async def chat(self, messages, tools=None, response_format=None, model=None):
        return LLMResponse(content="ok", tool_calls=())


@pytest.fixture
def vault(tmp_vault: Path) -> Vault:
    instance = Vault(tmp_vault, VaultRole.CONSOLIDATION)
    instance.ensure_initialized()
    return instance


@pytest.fixture
def batch(vault: Vault) -> DailyConsolidation:
    return DailyConsolidation(vault)


def _write(vault: Vault, rel_path: str, text: str) -> None:
    path = vault.root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_promotes_archives_and_rebuilds_index(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    _write(vault, "00_inbox/plain.md", "# Plain note\n\nbody text\n")

    report = asyncio.run(batch.run())

    assert report.processed_inbox == ("plain.md", "rule.md")
    assert report.promoted[0].endswith("-plain")
    assert report.promoted[1] == "2025-01-01-testing-rule"
    assert report.archived == ("99_archive/plain.md", "99_archive/rule.md")
    assert report.skipped == ()
    assert report.index_updated is True

    rule = vault.read_note("10_memory/rules/2025-01-01-testing-rule.md")
    assert "id: 2025-01-01-testing-rule" in rule
    assert "source: 00_inbox/rule.md" in rule
    assert "## How to apply\nAlways." in rule
    plain = vault.read_note(f"10_memory/decisions/{report.promoted[0]}.md")
    assert "body text" in plain

    assert not (vault.root / "00_inbox" / "rule.md").exists()
    assert (vault.root / "99_archive" / "rule.md").read_text(encoding="utf-8") == _RULE_NOTE

    index = vault.read_memory_index()
    assert "[2025-01-01-testing-rule] (rule/testing) Test rule" in index
    assert "`10_memory/rules/2025-01-01-testing-rule.md`" in index


def test_rerun_does_not_ingest_twice(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    first = asyncio.run(batch.run())

    second = asyncio.run(batch.run())

    assert first.promoted == ("2025-01-01-testing-rule",)
    assert second.processed_inbox == ()
    assert second.promoted == ()
    assert second.archived == ()
    assert second.index_updated is False
    assert len(vault.list_notes("10_memory")) == 1


def test_already_ingested_note_is_only_archived(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    asyncio.run(batch.run())
    shutil.copyfile(vault.root / "99_archive" / "rule.md", vault.root / "00_inbox" / "rule.md")

    report = asyncio.run(batch.run())

    assert report.promoted == ()
    assert report.skipped == ("rule.md",)
    assert report.archived == ("99_archive/rule-2.md",)
    assert len(vault.list_notes("10_memory")) == 1


def test_unreadable_note_is_skipped_and_kept(vault: Vault, batch: DailyConsolidation) -> None:
    (vault.root / "00_inbox" / "binary.md").write_bytes(b"\xff\xfe\x00\x01")
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)

    report = asyncio.run(batch.run())

    assert report.skipped == ("binary.md",)
    assert report.promoted == ("2025-01-01-testing-rule",)
    assert (vault.root / "00_inbox" / "binary.md").exists()
    assert len(vault.list_notes("10_memory")) == 1


def test_nested_inbox_notes_are_left_alone(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/sub/pending.md", "# Not ready\n")

    report = asyncio.run(batch.run())

    assert report.processed_inbox == ()
    assert report.promoted == ()
    assert (vault.root / "00_inbox" / "sub" / "pending.md").exists()


def test_id_collision_keeps_the_existing_memory(vault: Vault, batch: DailyConsolidation) -> None:
    vault.create_memory_note("10_memory/rules/2025-01-01-shared.md", "---\nid: 2025-01-01-shared\n---\nold\n")
    _write(
        vault,
        "00_inbox/shared.md",
        "---\nid: 2025-01-01-shared\ntype: rule\n---\n# New rule\n\nnew body\n",
    )

    report = asyncio.run(batch.run())

    assert report.promoted == ("2025-01-01-shared-2",)
    assert vault.read_note("10_memory/rules/2025-01-01-shared.md").endswith("old\n")
    assert "new body" in vault.read_note("10_memory/rules/2025-01-01-shared-2.md")


def test_archive_collision_uses_a_suffix(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "99_archive/rule.md", "older\n")
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)

    report = asyncio.run(batch.run())

    assert report.archived == ("99_archive/rule-2.md",)
    assert (vault.root / "99_archive" / "rule.md").read_text(encoding="utf-8") == "older\n"


@pytest.mark.anyio
async def test_concurrent_runs_are_serialized(vault: Vault, batch: DailyConsolidation) -> None:
    for index in range(5):
        _write(vault, f"00_inbox/note-{index}.md", f"# Note {index}\n")

    reports = await asyncio.gather(batch.run(), batch.run(), batch.run())

    assert sum(len(report.promoted) for report in reports) == 5
    assert len(vault.list_notes("10_memory")) == 5


def test_session_role_cannot_consolidate(tmp_vault: Path) -> None:
    with pytest.raises(PermissionError):
        DailyConsolidation(Vault(tmp_vault))


def test_manual_endpoint_and_daily_job(tmp_path: Path) -> None:
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "agents.db",
    )
    inbox = settings.obsidian_vault_path / "00_inbox"
    inbox.mkdir(parents=True)
    (inbox / "note.md").write_text("# Filed\n\nbody\n", encoding="utf-8")
    app = create_app(settings, llm=FakeLLM(), bash_sandbox=BashSandbox(settings.workspace_path))

    with TestClient(app) as client:
        assert "daily_consolidation" in {job.id for job in app.state.scheduler.list_jobs()}
        response = client.post("/api/consolidation/run")

        assert response.status_code == 200
        report: dict[str, Any] = response.json()
        assert report["processed_inbox"] == ["note.md"]
        assert len(report["promoted"]) == 1
        assert report["index_updated"] is True
        assert not (inbox / "note.md").exists()
        assert "10_memory/decisions/" in (settings.obsidian_vault_path / "MEMORY.md").read_text(encoding="utf-8")


def test_default_index_day_is_today(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/today.md", "# Today\n")

    report = asyncio.run(batch.run())

    assert report.promoted == (f"{date.today().isoformat()}-today",)


def test_same_source_with_new_content_is_ingested(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    first = asyncio.run(batch.run())
    _write(vault, "00_inbox/rule.md", _RULE_NOTE.replace("Always.", "Only on Fridays."))

    second = asyncio.run(batch.run())

    assert first.promoted == ("2025-01-01-testing-rule",)
    assert second.promoted == ("2025-01-01-testing-rule-2",)
    assert second.skipped == ()
    assert second.archived == ("99_archive/rule-2.md",)
    assert len(vault.list_notes("10_memory")) == 2
    assert "Only on Fridays." in vault.read_note("10_memory/rules/2025-01-01-testing-rule-2.md")
    assert "Always." in vault.read_note("10_memory/rules/2025-01-01-testing-rule.md")


def test_interrupted_run_archives_without_reingesting(vault: Vault, batch: DailyConsolidation) -> None:
    digest = hashlib.sha256(_RULE_NOTE.encode("utf-8")).hexdigest()
    vault.create_memory_note(
        "10_memory/rules/2025-01-01-testing-rule.md",
        "---\nid: 2025-01-01-testing-rule\ntype: rule\narea: testing\ncreated: 2025-01-01\n"
        f"source: 00_inbox/rule.md\nsource_digest: {digest}\n---\n# Test rule\n\nfiled earlier\n",
    )
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)

    report = asyncio.run(batch.run())

    assert report.promoted == ()
    assert report.skipped == ("rule.md",)
    assert report.archived == ("99_archive/rule.md",)
    assert len(vault.list_notes("10_memory")) == 1


def test_memory_note_without_digest_dedupes_by_body(vault: Vault, batch: DailyConsolidation) -> None:
    vault.create_memory_note(
        "10_memory/rules/2025-01-01-testing-rule.md",
        "---\nid: 2025-01-01-testing-rule\ntype: rule\narea: testing\ncreated: 2025-01-01\n"
        "source: 00_inbox/rule.md\n---\n# Test rule\n\n## Why\nBecause.\n\n"
        "## How to apply\nAlways.\n",
    )
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)

    report = asyncio.run(batch.run())

    assert report.promoted == ()
    assert report.archived == ("99_archive/rule.md",)
    assert len(vault.list_notes("10_memory")) == 1


_HAND_WRITTEN_INDEX = "# Memory\n\n- hand-written rule: ship small changes\n"


def test_hand_written_index_is_kept_on_first_run(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "MEMORY.md", _HAND_WRITTEN_INDEX)
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)

    report = asyncio.run(batch.run())

    index = vault.read_memory_index()
    assert report.index_updated is True
    assert index.startswith(_HAND_WRITTEN_INDEX)
    assert "- [2025-01-01-testing-rule] (rule/testing) Test rule" in index


def test_hand_written_index_survives_empty_and_repeated_runs(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "MEMORY.md", _HAND_WRITTEN_INDEX)

    empty = asyncio.run(batch.run())

    assert empty.processed_inbox == ()
    assert empty.index_updated is False
    assert vault.read_memory_index() == _HAND_WRITTEN_INDEX

    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    asyncio.run(batch.run())
    _write(vault, "00_inbox/plain.md", "# Plain note\n")
    rerun = asyncio.run(batch.run())

    index = vault.read_memory_index()
    assert rerun.index_updated is True
    assert index.count(_HAND_WRITTEN_INDEX.strip()) == 1
    assert index.count("<!-- my-agents:index:begin -->") == 1
    assert index.count("- [2025-01-01-testing-rule]") == 1
    assert index.startswith(_HAND_WRITTEN_INDEX)


def test_generated_index_updates_in_place(vault: Vault, batch: DailyConsolidation) -> None:
    _write(vault, "00_inbox/rule.md", _RULE_NOTE)
    asyncio.run(batch.run())
    assert vault.read_memory_index().startswith("# Memory\n\n<!-- my-agents:index:begin -->")

    _write(vault, "00_inbox/plain.md", "# Plain note\n")
    asyncio.run(batch.run())

    index = vault.read_memory_index()
    assert index.count("<!-- my-agents:index:begin -->") == 1
    assert "- [2025-01-01-testing-rule]" in index
    assert index.count("`10_memory/") == 2
