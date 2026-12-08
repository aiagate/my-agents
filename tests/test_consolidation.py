"""Daily consolidation batch: permissions, planning, archiving and vault git."""

import asyncio
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from my_agents.llm import LLMResponse
from my_agents.memory import (
    CONSOLIDATION_RESPONSE_FORMAT,
    ConsolidationReport,
    DailyConsolidationBatch,
    NoteDocument,
    NoteFrontMatter,
    VaultAdapter,
    VaultRole,
    init_vault,
    parse_note,
    render_note,
)
from my_agents.memory import consolidation as consolidation_module
from my_agents.result import AppError, Err, Ok, Result


class ScriptedLLM:
    def __init__(self, responses: list[Result[LLMResponse, AppError]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "response_format": response_format,
                "model": model,
            }
        )
        return self._responses.pop(0)


class DelayedLLM(ScriptedLLM):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        await asyncio.sleep(0.05)
        return await super().chat(messages, tools, response_format, model)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _response(content: str) -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=content, tool_calls=()))


def _plan(
    promotions: list[dict[str, object]], discarded: list[str] | None = None
) -> str:
    return json.dumps({"promotions": promotions, "discarded_notes": discarded or []})


def _promotion(**overrides: object) -> dict[str, object]:
    promotion: dict[str, object] = {
        "slug": "no-force-push",
        "type": "rule",
        "area": "git",
        "title": "Never force-push shared branches",
        "why": "Rewriting shared history breaks other clones.",
        "how_to_apply": "Use --force-with-lease only on personal branches.",
        "replaces_id": "",
        "source_notes": ["memo.md"],
    }
    promotion.update(overrides)
    return promotion


def _unmerged(title: str = "Inbox memo") -> NoteDocument:
    return NoteDocument(
        frontmatter=NoteFrontMatter(
            id="2025-01-01-inbox",
            type="rule",
            area="git",
            status="unmerged",
            created="2025-01-01",
        ),
        body=f"# {title}\n\n## Why\nBecause.\n\n## How to apply\nAlways.",
    )


@pytest.fixture
def vault(tmp_vault: Path) -> Path:
    result = init_vault(tmp_vault)
    assert isinstance(result, Ok)
    return result.value


@pytest.fixture
def consolidation(vault: Path) -> VaultAdapter:
    return VaultAdapter(vault, VaultRole.CONSOLIDATION)


@pytest.mark.anyio
async def test_session_role_is_denied(vault: Path) -> None:
    llm = ScriptedLLM([])
    batch = DailyConsolidationBatch(VaultAdapter(vault, VaultRole.SESSION), llm)

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "permission_denied"
    assert llm.calls == []


@pytest.mark.anyio
async def test_empty_inbox_skips_llm_and_git(vault: Path) -> None:
    head = _git(vault, "rev-parse", "HEAD")
    llm = ScriptedLLM([])
    batch = DailyConsolidationBatch(VaultAdapter(vault, VaultRole.CONSOLIDATION), llm)

    result = await batch.run()

    assert isinstance(result, Ok)
    assert result.value == ConsolidationReport(0, (), (), (), False, "")
    assert llm.calls == []
    assert _git(vault, "rev-parse", "HEAD") == head


@pytest.mark.anyio
async def test_consolidation_promotes_indexes_archives_and_commits(
    vault: Path, consolidation: VaultAdapter
) -> None:
    created = consolidation.append_inbox("memo", _unmerged())
    assert isinstance(created, Ok)
    original = created.value.read_text(encoding="utf-8")
    today = date.today().isoformat()
    note_id = f"{today}-no-force-push"
    llm = ScriptedLLM([_response(_plan([_promotion()]))])
    batch = DailyConsolidationBatch(consolidation, llm, light_model="light")

    result = await batch.run()

    assert isinstance(result, Ok)
    report = result.value
    assert report.processed_inbox == 1
    assert report.promoted_ids == (note_id,)
    assert report.replaced_ids == ()
    assert report.archived_files == ("99_archive/memo.md",)
    assert report.committed is True
    assert len(report.commit_sha) == 40
    assert llm.calls[0]["model"] == "light"
    assert llm.calls[0]["response_format"] is CONSOLIDATION_RESPONSE_FORMAT

    note_path = vault / "10_memory" / "rules" / f"{note_id}.md"
    assert note_path.is_file()
    parsed = parse_note(note_path.read_text(encoding="utf-8"), note_path)
    assert isinstance(parsed, Ok)
    note = parsed.value
    assert note.frontmatter.status == "active"
    assert note.frontmatter.created == today
    assert note.frontmatter.source == "daily-batch"
    assert note.title == "Never force-push shared branches"
    assert "## Why" in note.body
    assert "## How to apply" in note.body

    index = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert f"[{note_id}]" in index
    assert f"10_memory/rules/{note_id}.md" in index
    assert list((vault / "00_inbox").glob("*.md")) == []
    assert (vault / "99_archive" / "memo.md").read_text(encoding="utf-8") == original
    assert _git(vault, "log", "-1", "--pretty=%s") == (
        "consolidation: daily memory batch"
    )
    assert _git(vault, "status", "--porcelain") == ""


@pytest.mark.anyio
async def test_replaces_id_keeps_old_file_and_updates_index(
    vault: Path, consolidation: VaultAdapter
) -> None:
    old = NoteDocument(
        frontmatter=NoteFrontMatter(
            id="2025-01-01-old",
            type="rule",
            area="git",
            status="active",
            created="2025-01-01",
        ),
        body="# Old force-push rule\n\n## Why\nOld.\n\n## How to apply\nOld.",
    )
    assert isinstance(consolidation.promote_memory(old), Ok)
    assert isinstance(consolidation.regenerate_memory_index(), Ok)
    assert isinstance(consolidation.append_inbox("update", _unmerged()), Ok)
    today = date.today().isoformat()
    new_id = f"{today}-new-rule"
    llm = ScriptedLLM(
        [
            _response(
                _plan(
                    [
                        _promotion(
                            slug="new-rule",
                            title="Allow force-with-lease",
                            replaces_id="2025-01-01-old",
                            source_notes=["update.md"],
                        )
                    ]
                )
            )
        ]
    )

    result = await DailyConsolidationBatch(consolidation, llm).run()

    assert isinstance(result, Ok)
    assert result.value.promoted_ids == (new_id,)
    assert result.value.replaced_ids == ("2025-01-01-old",)
    old_path = vault / "10_memory" / "rules" / "2025-01-01-old.md"
    assert old_path.is_file()
    parsed = parse_note(old_path.read_text(encoding="utf-8"), old_path)
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "replaced"
    assert parsed.value.frontmatter.replaced_by == new_id
    assert (vault / "10_memory" / "rules" / f"{new_id}.md").is_file()
    index = (vault / "MEMORY.md").read_text(encoding="utf-8")
    assert "2025-01-01-old" not in index
    assert f"[{new_id}]" in index


@pytest.mark.anyio
async def test_same_day_slugs_get_unique_ids(
    vault: Path, consolidation: VaultAdapter
) -> None:
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    today = date.today().isoformat()
    llm = ScriptedLLM(
        [
            _response(
                _plan(
                    [
                        _promotion(slug="same", title="First"),
                        _promotion(slug="same", title="Second"),
                    ]
                )
            )
        ]
    )

    result = await DailyConsolidationBatch(consolidation, llm).run()

    assert isinstance(result, Ok)
    assert result.value.promoted_ids == (
        f"{today}-same",
        f"{today}-same-2",
    )
    assert (vault / "10_memory" / "rules" / f"{today}-same.md").is_file()
    assert (vault / "10_memory" / "rules" / f"{today}-same-2.md").is_file()


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(Err(AppError("llm_http_error", "boom")), id="llm-error"),
        pytest.param(_response("not json"), id="invalid-json"),
        pytest.param(
            _response(json.dumps({"promotions": "nope", "discarded_notes": []})),
            id="promotions-not-list",
        ),
        pytest.param(
            _response(_plan([_promotion(type="wizard")])),
            id="invalid-type",
        ),
        pytest.param(
            _response(_plan([_promotion(slug="")])),
            id="empty-slug",
        ),
        pytest.param(
            _response(_plan([_promotion(title="")])),
            id="empty-title",
        ),
    ],
)
@pytest.mark.anyio
async def test_llm_failure_keeps_inbox_untouched(
    vault: Path,
    consolidation: VaultAdapter,
    response: Result[LLMResponse, AppError],
) -> None:
    created = consolidation.append_inbox("memo", _unmerged())
    assert isinstance(created, Ok)
    before = created.value.read_text(encoding="utf-8")
    head = _git(vault, "rev-parse", "HEAD")
    batch = DailyConsolidationBatch(consolidation, ScriptedLLM([response]))

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "consolidation_llm_failed"
    assert created.value.is_file()
    assert created.value.read_text(encoding="utf-8") == before
    assert list((vault / "10_memory").rglob("*.md")) == []
    assert _git(vault, "rev-parse", "HEAD") == head


@pytest.mark.parametrize(
    ("inbox_names", "plan"),
    [
        pytest.param(["memo"], _plan([], []), id="empty-plan"),
        pytest.param(
            ["memo", "other"],
            _plan([_promotion(source_notes=["memo.md"])], []),
            id="uncovered-inbox",
        ),
    ],
)
@pytest.mark.anyio
async def test_incomplete_plan_keeps_inbox_untouched(
    vault: Path,
    consolidation: VaultAdapter,
    inbox_names: list[str],
    plan: str,
) -> None:
    for name in inbox_names:
        assert isinstance(consolidation.append_inbox(name, _unmerged()), Ok)
    head = _git(vault, "rev-parse", "HEAD")
    batch = DailyConsolidationBatch(consolidation, ScriptedLLM([_response(plan)]))

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "consolidation_llm_failed"
    assert sorted(path.name for path in (vault / "00_inbox").glob("*.md")) == [
        f"{name}.md" for name in sorted(inbox_names)
    ]
    assert list((vault / "10_memory").rglob("*.md")) == []
    assert _git(vault, "rev-parse", "HEAD") == head


@pytest.mark.anyio
async def test_inbox_file_promoted_and_discarded_is_rejected(
    vault: Path, consolidation: VaultAdapter
) -> None:
    created = consolidation.append_inbox("memo", _unmerged())
    assert isinstance(created, Ok)
    head = _git(vault, "rev-parse", "HEAD")
    batch = DailyConsolidationBatch(
        consolidation, ScriptedLLM([_response(_plan([_promotion()], ["memo.md"]))])
    )

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "consolidation_llm_failed"
    assert created.value.is_file()
    assert list((vault / "10_memory").rglob("*.md")) == []
    assert batch._pending_commit_paths == set()
    assert _git(vault, "rev-parse", "HEAD") == head


@pytest.mark.parametrize(
    "promotions",
    [
        pytest.param(
            [_promotion(slug="missing-replace", replaces_id="missing")],
            id="unknown-replaces-id",
        ),
        pytest.param(
            [
                _promotion(slug="first-replace", replaces_id="2025-01-01-old"),
                _promotion(slug="second-replace", replaces_id="2025-01-01-old"),
            ],
            id="duplicate-replaces-id",
        ),
    ],
)
@pytest.mark.anyio
async def test_invalid_replaces_ids_are_rejected_before_memory_writes(
    vault: Path,
    consolidation: VaultAdapter,
    promotions: list[dict[str, object]],
) -> None:
    old = NoteDocument(
        frontmatter=NoteFrontMatter(
            id="2025-01-01-old",
            type="rule",
            area="git",
            status="active",
            created="2025-01-01",
        ),
        body="# Old rule\n\n## Why\nOld.\n\n## How to apply\nOld.",
    )
    assert isinstance(consolidation.promote_memory(old), Ok)
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    batch = DailyConsolidationBatch(
        consolidation, ScriptedLLM([_response(_plan(promotions))])
    )

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "consolidation_llm_failed"
    assert sorted(path.name for path in (vault / "10_memory").rglob("*.md")) == [
        "2025-01-01-old.md"
    ]
    old_path = vault / "10_memory" / "rules" / "2025-01-01-old.md"
    parsed = parse_note(old_path.read_text(encoding="utf-8"), old_path)
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "active"
    assert (vault / "00_inbox" / "memo.md").is_file()


@pytest.mark.anyio
async def test_same_day_slug_replacement_avoids_replaced_ids(
    vault: Path, consolidation: VaultAdapter
) -> None:
    today = date.today().isoformat()
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    first = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM(
            [
                _response(
                    _plan(
                        [
                            _promotion(
                                slug="same",
                                title="First rule",
                                source_notes=["memo.md"],
                            )
                        ]
                    )
                )
            ]
        ),
    )
    first_result = await first.run()
    assert isinstance(first_result, Ok)
    first_id = f"{today}-same"
    assert first_result.value.promoted_ids == (first_id,)

    assert isinstance(consolidation.append_inbox("update", _unmerged()), Ok)
    second = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM(
            [
                _response(
                    _plan(
                        [
                            _promotion(
                                slug="same",
                                title="Second rule",
                                replaces_id=first_id,
                                source_notes=["update.md"],
                            )
                        ]
                    )
                )
            ]
        ),
    )

    second_result = await second.run()

    assert isinstance(second_result, Ok)
    assert second_result.value.promoted_ids == (f"{today}-same-2",)
    assert second_result.value.replaced_ids == (first_id,)
    old_path = vault / "10_memory" / "rules" / f"{first_id}.md"
    parsed = parse_note(old_path.read_text(encoding="utf-8"), old_path)
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "replaced"
    assert (vault / "10_memory" / "rules" / f"{today}-same-2.md").is_file()


@pytest.mark.anyio
async def test_concurrent_runs_are_serialized_by_the_lock(
    vault: Path, consolidation: VaultAdapter
) -> None:
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    llm = DelayedLLM([_response(_plan([_promotion()]))])
    batch = DailyConsolidationBatch(consolidation, llm)

    results = await asyncio.gather(batch.run(), batch.run())

    assert isinstance(results[0], Ok)
    assert isinstance(results[1], Ok)
    assert sorted(
        (results[0].value.processed_inbox, results[1].value.processed_inbox)
    ) == [0, 1]
    assert len(llm.calls) == 1
    assert list((vault / "00_inbox").glob("*.md")) == []


@pytest.mark.anyio
async def test_commit_never_includes_unrelated_worktree_or_staged_files(
    vault: Path, consolidation: VaultAdapter
) -> None:
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    (vault / "wip.md").write_text("base wip\n", encoding="utf-8")
    (vault / "staged.md").write_text("base staged\n", encoding="utf-8")
    _git(vault, "add", "wip.md", "staged.md")
    _git(vault, "commit", "-q", "-m", "user files")
    (vault / "wip.md").write_text("working change\n", encoding="utf-8")
    (vault / "untracked.md").write_text("untracked\n", encoding="utf-8")
    (vault / "staged.md").write_text("staged change\n", encoding="utf-8")
    _git(vault, "add", "staged.md")

    result = await DailyConsolidationBatch(
        consolidation, ScriptedLLM([_response(_plan([_promotion()]))])
    ).run()

    assert isinstance(result, Ok)
    committed = _git(vault, "show", "--pretty=", "--name-only", "HEAD").splitlines()
    assert "MEMORY.md" in committed
    assert "99_archive/memo.md" in committed
    assert not {"wip.md", "staged.md", "untracked.md"} & set(committed)
    assert _git(vault, "show", "HEAD:wip.md") == "base wip"
    assert _git(vault, "show", "HEAD:staged.md") == "base staged"
    assert _git(vault, "diff", "--cached", "--name-only") == "staged.md"
    status = _git(vault, "status", "--porcelain")
    assert " M wip.md" in status
    assert "M  staged.md" in status
    assert "?? untracked.md" in status


@pytest.mark.anyio
async def test_commit_treats_glob_characters_in_names_literally(
    vault: Path, consolidation: VaultAdapter
) -> None:
    unrelated = vault / "99_archive" / "note1.md"
    unrelated.write_text("original\n", encoding="utf-8")
    _git(vault, "add", "99_archive/note1.md")
    _git(vault, "commit", "-q", "-m", "user file")
    unrelated.write_text("user edit\n", encoding="utf-8")
    inbox_file = vault / "00_inbox" / "note[1].md"
    inbox_file.write_text(render_note(_unmerged()), encoding="utf-8")
    batch = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM([_response(_plan([_promotion(source_notes=["note[1].md"])]))]),
    )

    result = await batch.run()

    assert isinstance(result, Ok)
    assert result.value.committed is True
    assert result.value.archived_files == ("99_archive/note[1].md",)
    committed = _git(vault, "show", "--pretty=", "--name-only", "HEAD").splitlines()
    assert "99_archive/note[1].md" in committed
    assert "99_archive/note1.md" not in committed
    assert _git(vault, "show", "HEAD:99_archive/note1.md") == "original"
    assert _git(vault, "diff", "--cached", "--name-only") == ""
    assert _git(vault, "diff", "--name-only") == "99_archive/note1.md"


@pytest.mark.anyio
async def test_pending_state_predicts_a_colliding_archive_destination(
    vault: Path,
    consolidation: VaultAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = vault / "99_archive" / "memo.md"
    existing.write_text("older archive\n", encoding="utf-8")
    _git(vault, "add", "99_archive/memo.md")
    _git(vault, "commit", "-q", "-m", "user archive")
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    state_path = tmp_path / "pending-commit.json"
    real_git = consolidation_module._git

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    monkeypatch.setattr(consolidation_module, "_git", failing_commit)
    batch = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM([_response(_plan([_promotion()]))]),
        pending_state_path=state_path,
    )

    failed = await batch.run()

    assert isinstance(failed, Err)
    pending_paths = json.loads(state_path.read_text(encoding="utf-8"))
    assert "99_archive/memo-2.md" in pending_paths
    assert "99_archive/memo.md" not in pending_paths
    assert existing.read_text(encoding="utf-8") == "older archive\n"


@pytest.mark.anyio
async def test_pending_state_predicts_same_batch_archive_collisions(
    vault: Path,
    consolidation: VaultAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = vault / "99_archive" / "memo.md"
    existing.write_text("older archive\n", encoding="utf-8")
    _git(vault, "add", "99_archive/memo.md")
    _git(vault, "commit", "-q", "-m", "user archive")
    # Lexicographic order puts memo-2.md first, so memo.md must skip both the
    # pre-existing archive and the destination reserved by memo-2.md.
    assert isinstance(consolidation.append_inbox("memo-2", _unmerged()), Ok)
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    state_path = tmp_path / "pending-commit.json"
    real_git = consolidation_module._git

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    monkeypatch.setattr(consolidation_module, "_git", failing_commit)
    batch = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM(
            [_response(_plan([_promotion(source_notes=["memo-2.md", "memo.md"])]))]
        ),
        pending_state_path=state_path,
    )

    failed = await batch.run()

    assert isinstance(failed, Err)
    pending_paths = json.loads(state_path.read_text(encoding="utf-8"))
    assert "99_archive/memo-2.md" in pending_paths
    assert "99_archive/memo-3.md" in pending_paths
    assert "99_archive/memo.md" not in pending_paths
    assert existing.read_text(encoding="utf-8") == "older archive\n"
    assert list((vault / "00_inbox").glob("*.md")) == []

    monkeypatch.setattr(consolidation_module, "_git", real_git)
    batch2 = DailyConsolidationBatch(
        consolidation, ScriptedLLM([]), pending_state_path=state_path
    )

    retried = await batch2.run()

    assert isinstance(retried, Ok)
    assert retried.value.processed_inbox == 0
    assert retried.value.committed is True
    assert len(retried.value.commit_sha) == 40
    assert not state_path.exists()
    assert _git(vault, "status", "--porcelain") == ""
    committed = _git(vault, "show", "--pretty=", "--name-only", "HEAD").splitlines()
    assert "99_archive/memo-2.md" in committed
    assert "99_archive/memo-3.md" in committed
    assert "00_inbox/memo-2.md" not in committed
    assert "00_inbox/memo.md" not in committed
    assert existing.read_text(encoding="utf-8") == "older archive\n"


@pytest.mark.anyio
async def test_archive_failure_keeps_inbox_and_queues_only_written_memory_paths(
    vault: Path,
    consolidation: VaultAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = consolidation.append_inbox("memo", _unmerged())
    assert isinstance(created, Ok)
    head = _git(vault, "rev-parse", "HEAD")

    def failing_archive(adapter: VaultAdapter, path: Path) -> Result[Path, AppError]:
        return Err(AppError("vault_io_failed", "injected archive failure"))

    monkeypatch.setattr(VaultAdapter, "archive_inbox_file", failing_archive)
    batch = DailyConsolidationBatch(
        consolidation, ScriptedLLM([_response(_plan([_promotion()]))])
    )

    result = await batch.run()

    assert isinstance(result, Err)
    assert result.error.code == "vault_io_failed"
    assert batch._pending_commit_paths
    assert "00_inbox/memo.md" not in batch._pending_commit_paths
    assert "99_archive/memo.md" not in batch._pending_commit_paths
    assert any(path.startswith("10_memory/") for path in batch._pending_commit_paths)
    assert "MEMORY.md" in batch._pending_commit_paths
    assert _git(vault, "rev-parse", "HEAD") == head
    assert created.value.is_file()


@pytest.mark.anyio
async def test_pending_commit_state_survives_a_restart(
    vault: Path,
    consolidation: VaultAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_path = tmp_path / "pending-commit.json"
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    real_git = consolidation_module._git
    head = _git(vault, "rev-parse", "HEAD")

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    monkeypatch.setattr(consolidation_module, "_git", failing_commit)
    batch1 = DailyConsolidationBatch(
        consolidation,
        ScriptedLLM([_response(_plan([_promotion()]))]),
        pending_state_path=state_path,
    )

    failed = await batch1.run()

    assert isinstance(failed, Err)
    assert failed.error.code == "vault_git_failed"
    assert state_path.is_file()
    pending_paths = json.loads(state_path.read_text(encoding="utf-8"))
    assert "00_inbox/memo.md" in pending_paths
    assert "99_archive/memo.md" in pending_paths
    del batch1

    monkeypatch.setattr(consolidation_module, "_git", real_git)
    batch2 = DailyConsolidationBatch(
        consolidation, ScriptedLLM([]), pending_state_path=state_path
    )

    retried = await batch2.run()

    assert isinstance(retried, Ok)
    assert retried.value.processed_inbox == 0
    assert retried.value.committed is True
    assert len(retried.value.commit_sha) == 40
    assert _git(vault, "rev-parse", "HEAD") != head
    assert _git(vault, "status", "--porcelain") == ""
    assert _git(vault, "log", "-1", "--pretty=%s") == (
        "consolidation: daily memory batch"
    )
    assert not state_path.exists()


@pytest.mark.anyio
async def test_commit_pending_finishes_old_work_and_leaves_new_inbox_alone(
    vault: Path,
    consolidation: VaultAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_path = tmp_path / "pending-commit.json"
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    real_git = consolidation_module._git

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    monkeypatch.setattr(consolidation_module, "_git", failing_commit)
    llm = ScriptedLLM([_response(_plan([_promotion()]))])
    batch = DailyConsolidationBatch(consolidation, llm, pending_state_path=state_path)
    failed = await batch.run()
    assert isinstance(failed, Err)
    assert state_path.is_file()
    calls_before = len(llm.calls)

    # A new note arrives while the old commit is still pending.
    fresh_path = consolidation.append_inbox("fresh", _unmerged("Fresh inbox memo"))
    assert isinstance(fresh_path, Ok)

    monkeypatch.setattr(consolidation_module, "_git", real_git)
    committed = await batch.commit_pending()

    assert isinstance(committed, Ok)
    assert committed.value.processed_inbox == 0
    assert committed.value.promoted_ids == ()
    assert committed.value.archived_files == ()
    assert committed.value.committed is True
    assert len(committed.value.commit_sha) == 40
    assert len(llm.calls) == calls_before
    assert not state_path.exists()
    assert batch._pending_commit_paths == set()

    # The new unmerged note is untouched and stayed out of the recovered commit.
    assert fresh_path.value.is_file()
    parsed = parse_note(fresh_path.value.read_text(encoding="utf-8"), fresh_path.value)
    assert isinstance(parsed, Ok)
    assert parsed.value.frontmatter.status == "unmerged"
    committed_paths = _git(
        vault, "show", "--pretty=", "--name-only", "HEAD"
    ).splitlines()
    assert "99_archive/memo.md" in committed_paths
    assert "00_inbox/fresh.md" not in committed_paths
    assert "99_archive/fresh.md" not in committed_paths
    assert _git(vault, "log", "-1", "--pretty=%s") == (
        "consolidation: daily memory batch"
    )

    # An empty pending set is a no-op: no LLM call and no new commit.
    head = _git(vault, "rev-parse", "HEAD")
    again = await batch.commit_pending()
    assert isinstance(again, Ok)
    assert again.value == ConsolidationReport(0, (), (), (), False, "")
    assert _git(vault, "rev-parse", "HEAD") == head
    assert len(llm.calls) == calls_before


@pytest.mark.anyio
async def test_corrupt_pending_state_is_ignored(
    vault: Path, consolidation: VaultAdapter, tmp_path: Path
) -> None:
    state_path = tmp_path / "pending-commit.json"
    state_path.write_text("{not json", encoding="utf-8")
    batch = DailyConsolidationBatch(
        consolidation, ScriptedLLM([]), pending_state_path=state_path
    )

    result = await batch.run()

    assert isinstance(result, Ok)
    assert result.value.processed_inbox == 0
    assert batch._pending_commit_paths == set()


@pytest.mark.anyio
async def test_failed_commit_is_retried_by_the_next_empty_inbox_run(
    vault: Path,
    consolidation: VaultAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(consolidation.append_inbox("memo", _unmerged()), Ok)
    real_git = consolidation_module._git

    def failing_commit(
        root: Path, *args: str
    ) -> Result[subprocess.CompletedProcess[str], AppError]:
        if "commit" in args and "--only" in args:
            return Err(AppError("vault_git_failed", "git commit failed", "injected"))
        return real_git(root, *args)

    monkeypatch.setattr(consolidation_module, "_git", failing_commit)
    batch = DailyConsolidationBatch(
        consolidation, ScriptedLLM([_response(_plan([_promotion()]))])
    )

    failed = await batch.run()

    assert isinstance(failed, Err)
    assert failed.error.code == "vault_git_failed"
    assert batch._pending_commit_paths
    assert _git(vault, "status", "--porcelain") != ""
    assert list((vault / "00_inbox").glob("*.md")) == []

    monkeypatch.setattr(consolidation_module, "_git", real_git)

    retried = await batch.run()

    assert isinstance(retried, Ok)
    assert retried.value.processed_inbox == 0
    assert retried.value.committed is True
    assert len(retried.value.commit_sha) == 40
    assert batch._pending_commit_paths == set()
    assert _git(vault, "status", "--porcelain") == ""
    assert _git(vault, "log", "-1", "--pretty=%s") == (
        "consolidation: daily memory batch"
    )
