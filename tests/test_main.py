"""Startup validation and host-side snapshot placement in create_app."""

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from my_agents.config import Settings
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app

_L2_OUTPUT = """=== FILE: MEMORY.md ===
# 記憶

- トピック: `memory/l2/topic.md`
=== END ===
=== FILE: memory/l2/topic.md ===
本文トピック
=== END ===
"""


def _model(text: str) -> FunctionModel:
    def respond(messages, info):
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(respond)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_relative_db_path_places_snapshot_under_resolved_host_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=Path("data/my_agents.db"),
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
        response = client.post("/api/consolidation/run")
        assert response.status_code == 200

    snapshot_dir = tmp_path / "data" / "vault_snapshots.git"
    assert (snapshot_dir / "HEAD").exists()
    assert not (settings.obsidian_vault_path / ".git").exists()
    log = subprocess.run(
        ["git", f"--git-dir={snapshot_dir}", "log", "--pretty=%s"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "chore(memory): daily consolidation" in log


@pytest.mark.parametrize("overlap", ["vault", "workspace"])
def test_create_app_rejects_snapshot_dir_overlapping_vault_or_workspace(tmp_path: Path, overlap: str) -> None:
    vault = tmp_path / "vault"
    workspace = tmp_path / "workspace"
    db_path = (vault if overlap == "vault" else workspace) / "state" / "my_agents.db"
    settings = Settings(obsidian_vault_path=vault, workspace_path=workspace, db_path=db_path)

    with pytest.raises(ValueError, match="snapshot_git_dir"):
        create_app(settings)


@pytest.mark.anyio
async def test_worker_failure_reports_once_without_payload(tmp_path: Path, monkeypatch) -> None:
    kinds = []
    monkeypatch.setattr("my_agents.error_reporting._post", lambda webhook, kind: kinds.append(kind))
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
        error_webhook_file=tmp_path / "hook",
    )
    app = create_app(
        settings,
        llm=ScriptedModel([reply("acknowledged", ())]),
        worker_llm=ScriptedModel([RuntimeError("sensitive worker failure")]),
        enable_scheduler=False,
    )
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        job = await app.state.workers.submit("private task")
        while (await app.state.workers.get_job(job.job_id)).status != "failed":
            await asyncio.sleep(0.01)
        while (await app.state.workers.list_jobs(status="failed")) and app.state.consumer._handlers:
            await asyncio.sleep(0.01)
    assert kinds == ["worker_failed"]
    log = (tmp_path / "error-events.jsonl").read_text()
    assert "sensitive worker failure" not in log and "private task" not in log
