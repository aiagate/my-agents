"""Dispatch CLI and background worker manager behavior."""

import asyncio
import errno
import hashlib
import json
import os
from collections.abc import AsyncIterator
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from my_agents.bus import EventBus, WorkerCompletedEvent
from my_agents.config import Settings
from my_agents.llm import LLMClient, LLMResponse, ToolCall
from my_agents.memory import VaultAdapter, VaultRole, init_vault, parse_note
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import BashOutput
from my_agents.sessions.background import (
    BackgroundTaskSpec,
    BackgroundWorkerManager,
    CuaRunner,
    WorkerKind,
)
from my_agents.sessions.dispatch import main, write_dispatch_spec


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    assert isinstance(await instance.start(), Ok)
    yield instance
    await instance.close()


class RecordingSandbox:
    def __init__(self, workspace: Path, vault_path: Path | None) -> None:
        self._workspace = workspace
        self._vault_path = vault_path
        self.commands: list[str] = []
        self.timeouts: list[int] = []

    @property
    def agent_workspace_path(self) -> Path:
        return self._workspace

    @property
    def agent_vault_path(self) -> Path | None:
        return self._vault_path

    @property
    def dispatch_command(self) -> str:
        return "python3 /opt/my-agents/dispatch.py"

    async def execute(
        self, command: str, timeout_sec: int
    ) -> Result[BashOutput, AppError]:
        self.commands.append(command)
        self.timeouts.append(timeout_sec)
        return Ok(
            BashOutput(
                stdout=f"stdout: {command}",
                stderr="",
                exit_code=0,
                timed_out=False,
                elapsed_sec=0.01,
            )
        )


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
        self.calls.append({"messages": messages, "tools": tools})
        if not self._responses:
            return Err(AppError("llm_exhausted", "no scripted response left"))
        return self._responses.pop(0)


class BlockingLLM:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        return _final("finished")


class RecordingCua:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any], int]] = []

    async def run(
        self,
        task_id: str,
        prompt: str,
        metadata: dict[str, Any],
        timeout_sec: int,
    ) -> Result[str, AppError]:
        self.calls.append((task_id, prompt, metadata, timeout_sec))
        return Ok("CUA finished")


def _final(text: str) -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=text, tool_calls=()))


def _bash(command: str, timeout_sec: int = 5) -> Ok[LLMResponse]:
    return Ok(
        LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id="call-1",
                    name="execute_bash",
                    arguments={"command": command, "timeout_sec": timeout_sec},
                ),
            ),
        )
    )


def _manager(
    tmp_path: Path,
    bus: EventBus,
    llm: LLMClient,
    *,
    cua_runner: CuaRunner | None = None,
    max_worker_rounds: int = 10,
    max_concurrent: int = 8,
) -> tuple[BackgroundWorkerManager, RecordingSandbox, VaultAdapter, Settings]:
    initialized = init_vault(tmp_path / "vault")
    assert isinstance(initialized, Ok)
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "my_agents.db",
        obsidian_vault_path=initialized.value,
        max_bash_timeout_sec=60,
    )
    vault = VaultAdapter(initialized.value, VaultRole.SESSION)
    sandbox = RecordingSandbox(tmp_path / "workspace", initialized.value)
    manager = BackgroundWorkerManager(
        settings,
        bus,
        llm,
        sandbox,
        vault,
        cua_runner=cua_runner,
        max_worker_rounds=max_worker_rounds,
        max_concurrent=max_concurrent,
    )
    return manager, sandbox, vault, settings


def _spec(
    task_id: str = "task-1",
    kind: str = "research",
    prompt: str = "look into it",
) -> BackgroundTaskSpec:
    return BackgroundTaskSpec(task_id, cast(WorkerKind, kind), prompt, 30)


# --- dispatch CLI ---


def test_write_dispatch_spec_writes_expected_json(tmp_path: Path) -> None:
    directory = tmp_path / "dispatch"
    written = write_dispatch_spec(
        directory, "research", "look into X", 30, {"depth": "quick"}, "task-1"
    )

    assert isinstance(written, Ok)
    assert written.value == directory / "task-1.json"
    payload = json.loads(written.value.read_text(encoding="utf-8"))
    assert payload["task_id"] == "task-1"
    assert payload["kind"] == "research"
    assert payload["prompt"] == "look into X"
    assert payload["timeout_sec"] == 30
    assert payload["metadata"] == {"depth": "quick"}
    datetime.fromisoformat(payload["created_at"])
    assert list(directory.glob("*.tmp")) == []


def test_write_dispatch_spec_generates_task_id(tmp_path: Path) -> None:
    written = write_dispatch_spec(tmp_path / "dispatch", "bash", "run", 5)
    assert isinstance(written, Ok)
    assert len(written.value.stem) == 32


@pytest.mark.parametrize(
    "writer",
    [
        lambda directory: write_dispatch_spec(directory, "invalid", "x", 10),
        lambda directory: write_dispatch_spec(directory, "bash", "   ", 10),
        lambda directory: write_dispatch_spec(directory, "bash", "x", 0),
        lambda directory: write_dispatch_spec(directory, "bash", "x", -1),
        lambda directory: write_dispatch_spec(directory, "bash", "x", True),
        lambda directory: write_dispatch_spec(
            directory, "bash", "x", 10, task_id="bad/id"
        ),
        lambda directory: write_dispatch_spec(directory, "bash", "x", 10, task_id=""),
        lambda directory: write_dispatch_spec(
            directory, "bash", "x", 10, {"bad": object()}
        ),
    ],
)
def test_write_dispatch_spec_rejects_invalid_input(tmp_path: Path, writer: Any) -> None:
    result = writer(tmp_path / "dispatch")
    assert isinstance(result, Err)
    assert result.error.code == "invalid_dispatch"


def test_write_dispatch_spec_never_writes_through_symlink(tmp_path: Path) -> None:
    directory = tmp_path / "dispatch"
    directory.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")
    (directory / "task-1.json").symlink_to(outside)

    written = write_dispatch_spec(directory, "bash", "x", 10, task_id="task-1")

    assert isinstance(written, Err)
    assert outside.read_text(encoding="utf-8") == "keep"


def test_cli_writes_spec_and_prints_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "dispatch"
    code = main(
        [
            "--kind",
            "bash",
            "--prompt",
            "run the tests",
            "--timeout-sec",
            "7",
            "--dispatch-dir",
            str(directory),
            "--task-id",
            "cli-1",
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out.strip()
    assert Path(printed) == directory / "cli-1.json"
    assert Path(printed).is_file()


def test_cli_uses_environment_dispatch_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "from-env"
    monkeypatch.setenv("MY_AGENTS_DISPATCH_DIR", str(directory))

    code = main(["--kind", "research", "--prompt", "dig", "--timeout-sec", "3"])

    assert code == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed.parent == directory


@pytest.mark.parametrize(
    "argv",
    [
        ["--kind", "bad", "--prompt", "x", "--timeout-sec", "1"],
        ["--kind", "bash", "--prompt", "x", "--timeout-sec", "0"],
        ["--kind", "bash", "--prompt", "x", "--timeout-sec", "1", "--task-id", "x/y"],
        [
            "--kind",
            "bash",
            "--prompt",
            "x",
            "--timeout-sec",
            "1",
            "--metadata-json",
            "[]",
        ],
        ["--kind", "bash", "--prompt", "x"],
        ["--kind", "bash", "--timeout-sec", "1"],
    ],
)
def test_cli_errors_exit_nonzero(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 1
    assert capsys.readouterr().err


# --- background worker manager ---


@pytest.mark.anyio
async def test_spawn_returns_before_worker_completes(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = BlockingLLM()
    manager, _, _, _ = _manager(tmp_path, bus, llm)
    try:
        spawned = await asyncio.wait_for(manager.spawn(_spec()), timeout=1)
        assert isinstance(spawned, Ok)
        await asyncio.wait_for(llm.entered.wait(), timeout=1)

        job = await bus.get_job("task-1")
        assert isinstance(job, Ok)
        assert job.value.status in ("queued", "running")

        llm.release.set()
        await manager.wait_all()
        completed = await bus.get_job("task-1")
        assert isinstance(completed, Ok)
        assert completed.value.status == "completed"
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_research_worker_uses_only_bash_and_writes_unmerged_inbox(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = ScriptedLLM([_bash("rg TODO src"), _final("## Findings\nFound two TODOs.")])
    manager, sandbox, vault, settings = _manager(tmp_path, bus, llm)
    try:
        spawned = await manager.spawn(_spec())
        assert isinstance(spawned, Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    assert sandbox.commands == ["rg TODO src"]
    assert len(llm.calls) == 2
    tool_names = [tool["function"]["name"] for tool in llm.calls[0]["tools"] or []]
    assert tool_names == ["execute_bash"]

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "completed"
    assert job.value.result_summary.startswith("## Findings")

    inbox_path = Path(job.value.inbox_path)
    assert inbox_path.parent == vault.root / "00_inbox"
    parsed = parse_note(inbox_path.read_text(encoding="utf-8"), inbox_path)
    assert isinstance(parsed, Ok)
    frontmatter = parsed.value.frontmatter
    today = date.today().isoformat()
    digest = hashlib.sha256(b"task-1").hexdigest()[:12]
    assert frontmatter.id == f"{today}-worker-task-1-{digest}"
    assert frontmatter.status == "unmerged"
    assert frontmatter.type == "reference"
    assert frontmatter.source == "worker:research"
    assert list((vault.root / "10_memory").rglob("*.md")) == []
    assert not (settings.workspace_path / "history.json").exists()

    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, WorkerCompletedEvent)
    assert event.task_id == "task-1"
    assert event.kind == "research"
    assert event.status == "completed"
    assert event.inbox_path == str(inbox_path)


@pytest.mark.anyio
async def test_worker_failure_publishes_failed_event(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = ScriptedLLM([Err(AppError("llm_unavailable", "model is down"))])
    manager, _, vault, _ = _manager(tmp_path, bus, llm)
    try:
        assert isinstance(await manager.spawn(_spec()), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "failed"
    assert "llm_unavailable" in job.value.result_summary
    assert list((vault.root / "00_inbox").glob("*.md")) == []

    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, WorkerCompletedEvent)
    assert event.status == "failed"
    assert event.inbox_path == ""
    assert "llm_unavailable" in event.summary


@pytest.mark.anyio
async def test_worker_exceeding_max_rounds_fails(tmp_path: Path, bus: EventBus) -> None:
    llm = ScriptedLLM([_bash("step one")])
    manager, sandbox, _, _ = _manager(tmp_path, bus, llm, max_worker_rounds=1)
    try:
        assert isinstance(await manager.spawn(_spec()), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    assert sandbox.commands == ["step one"]
    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "failed"
    assert "max_worker_rounds" in job.value.result_summary
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, WorkerCompletedEvent)
    assert event.status == "failed"


@pytest.mark.anyio
async def test_start_failure_skips_execute_and_publishes_failed(
    tmp_path: Path, bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedLLM([_bash("touch should-not-run")])
    manager, sandbox, _, _ = _manager(tmp_path, bus, llm)
    real_update = bus.update_job

    async def failing_update(job_id: str, **kwargs: Any) -> Any:
        if kwargs.get("status") == "running":
            return Err(AppError("db_unavailable", "database is locked"))
        return await real_update(job_id, **kwargs)

    monkeypatch.setattr(bus, "update_job", failing_update)
    try:
        assert isinstance(await manager.spawn(_spec(kind="bash")), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    assert llm.calls == []
    assert sandbox.commands == []
    event = await asyncio.wait_for(bus.next_event(), timeout=1)
    assert isinstance(event, WorkerCompletedEvent)
    assert event.status == "failed"
    assert "db_unavailable" in event.summary


@pytest.mark.anyio
async def test_cua_worker_uses_runner_and_writes_project_note(
    tmp_path: Path, bus: EventBus
) -> None:
    runner = RecordingCua()
    manager, sandbox, vault, _ = _manager(
        tmp_path, bus, ScriptedLLM([]), cua_runner=runner
    )
    try:
        assert isinstance(await manager.spawn(_spec(kind="cua")), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    assert runner.calls == [("task-1", "look into it", {}, 30)]
    assert sandbox.commands == []
    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "completed"
    note = parse_note(Path(job.value.inbox_path).read_text(encoding="utf-8"))
    assert isinstance(note, Ok)
    assert note.value.frontmatter.type == "project"
    assert note.value.frontmatter.source == "worker:cua"


@pytest.mark.anyio
async def test_cua_worker_without_runner_fails(tmp_path: Path, bus: EventBus) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([]))
    try:
        assert isinstance(await manager.spawn(_spec(kind="cua")), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "failed"
    assert "cua_unavailable" in job.value.result_summary


@pytest.mark.anyio
async def test_spawn_queues_at_capacity_and_runs_after_completion(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = BlockingLLM()
    manager, _, _, _ = _manager(tmp_path, bus, llm, max_concurrent=1)
    try:
        first = await manager.spawn(_spec("task-1"))
        assert isinstance(first, Ok)
        duplicate = await manager.spawn(_spec("task-1"))
        assert isinstance(duplicate, Err)
        assert duplicate.error.code == "duplicate_task"

        queued = await manager.spawn(_spec("task-2"))
        assert isinstance(queued, Ok)
        await asyncio.wait_for(llm.entered.wait(), timeout=1)

        # The second request is accepted, persisted and parked, not rejected.
        parked = await bus.get_job("task-2")
        assert isinstance(parked, Ok)
        assert parked.value.status == "queued"
        assert llm.calls == 1

        llm.release.set()
        await asyncio.wait_for(manager.wait_all(), timeout=2)
        assert llm.calls == 2
        for task_id in ("task-1", "task-2"):
            job = await bus.get_job(task_id)
            assert isinstance(job, Ok)
            assert job.value.status == "completed"
    finally:
        llm.release.set()
        await manager.stop()


@pytest.mark.anyio
async def test_spawn_rejects_invalid_specs(tmp_path: Path, bus: EventBus) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([]))
    try:
        empty_prompt = await manager.spawn(_spec(prompt="  "))
        assert isinstance(empty_prompt, Err)
        assert empty_prompt.error.code == "invalid_task"
        bad_kind = await manager.spawn(_spec(kind="filesystem"))
        assert isinstance(bad_kind, Err)
        assert bad_kind.error.code == "invalid_task"
        bad_timeout = await manager.spawn(BackgroundTaskSpec("task-3", "bash", "x", 0))
        assert isinstance(bad_timeout, Err)
        assert bad_timeout.error.code == "invalid_timeout"
        too_long = await manager.spawn(BackgroundTaskSpec("task-4", "bash", "x", 61))
        assert isinstance(too_long, Err)
        assert too_long.error.code == "invalid_timeout"
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_consolidation_vault_is_rejected(tmp_path: Path, bus: EventBus) -> None:
    initialized = init_vault(tmp_path / "vault")
    assert isinstance(initialized, Ok)
    vault = VaultAdapter(initialized.value, VaultRole.CONSOLIDATION)
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db.sqlite",
        obsidian_vault_path=initialized.value,
    )
    with pytest.raises(ValueError):
        BackgroundWorkerManager(
            settings,
            bus,
            ScriptedLLM([]),
            RecordingSandbox(tmp_path / "workspace", initialized.value),
            vault,
        )


@pytest.mark.anyio
async def test_stop_cancels_running_workers_cleanly(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = BlockingLLM()
    manager, _, _, _ = _manager(tmp_path, bus, llm)
    assert isinstance(await manager.spawn(_spec()), Ok)
    await asyncio.wait_for(llm.entered.wait(), timeout=1)

    await asyncio.wait_for(manager.stop(), timeout=2)

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "cancelled"


@pytest.mark.anyio
async def test_stop_before_task_starts_marks_job_cancelled(
    tmp_path: Path, bus: EventBus
) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([_final("never runs")]))
    assert isinstance(await manager.spawn(_spec()), Ok)

    # No await between spawn and stop, so the worker task never entered its body.
    await asyncio.wait_for(manager.stop(), timeout=2)

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "cancelled"


@pytest.mark.anyio
async def test_stop_accepting_rejects_spawn_and_cancels_pending(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = BlockingLLM()
    manager, _, _, _ = _manager(tmp_path, bus, llm, max_concurrent=1)
    assert isinstance(await manager.spawn(_spec("task-1")), Ok)
    assert isinstance(await manager.spawn(_spec("task-2")), Ok)
    await asyncio.wait_for(llm.entered.wait(), timeout=1)

    manager.stop_accepting()
    rejected = await manager.spawn(_spec("task-3"))
    assert isinstance(rejected, Err)
    assert rejected.error.code == "shutting_down"

    await asyncio.wait_for(manager.stop(), timeout=2)

    for task_id in ("task-1", "task-2"):
        job = await bus.get_job(task_id)
        assert isinstance(job, Ok)
        assert job.value.status == "cancelled"
    assert isinstance(await bus.get_job("task-3"), Err)


@pytest.mark.anyio
async def test_same_prefix_task_ids_do_not_collide_in_inbox(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = ScriptedLLM([_final("A done"), _final("B done")])
    manager, _, vault, _ = _manager(tmp_path, bus, llm)
    try:
        assert isinstance(await manager.spawn(_spec("sameprefix12_taskA")), Ok)
        assert isinstance(await manager.spawn(_spec("sameprefix12_taskB")), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    notes = sorted((vault.root / "00_inbox").glob("*.md"))
    assert len(notes) == 2
    ids: set[str] = set()
    digests: set[str] = set()
    for path in notes:
        parsed = parse_note(path.read_text(encoding="utf-8"), path)
        assert isinstance(parsed, Ok)
        note_id = parsed.value.frontmatter.id
        ids.add(note_id)
        digests.add(note_id.rsplit("-", 1)[1])
    expected = {
        hashlib.sha256(task_id.encode()).hexdigest()[:12]
        for task_id in ("sameprefix12_taskA", "sameprefix12_taskB")
    }
    assert len(ids) == 2
    assert digests == expected


@pytest.mark.anyio
async def test_recover_on_startup_fails_running_and_resumes_queued(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = ScriptedLLM([_final("queued resumed"), _final("dispatch resumed")])
    manager, _, _, _ = _manager(tmp_path, bus, llm)
    dispatch_dir = tmp_path / "workspace" / ".dispatch"
    dispatch_dir.mkdir(parents=True)
    assert isinstance(
        await bus.create_job("task-running", "bash", status="running"), Ok
    )
    assert isinstance(
        await bus.create_job(
            "task-queued",
            "research",
            payload={"prompt": "resume me", "timeout_sec": 5, "metadata": {}},
            status="queued",
        ),
        Ok,
    )
    assert isinstance(
        write_dispatch_spec(dispatch_dir, "bash", "drain me", 10, task_id="task-drain"),
        Ok,
    )
    try:
        recovered = await asyncio.wait_for(
            manager.recover_on_startup(dispatch_dir), timeout=2
        )
        assert isinstance(recovered, Ok)

        await manager.wait_all()

        interrupted = await bus.get_job("task-running")
        assert isinstance(interrupted, Ok)
        assert interrupted.value.status == "failed"
        assert interrupted.value.result_summary == "interrupted by server restart"
        for task_id in ("task-queued", "task-drain"):
            job = await bus.get_job(task_id)
            assert isinstance(job, Ok)
            assert job.value.status == "completed"
        assert not (dispatch_dir / "task-drain.json").exists()

        events: list[WorkerCompletedEvent] = []
        while True:
            try:
                event = await asyncio.wait_for(bus.next_event(), timeout=0.05)
            except TimeoutError:
                break
            assert isinstance(event, WorkerCompletedEvent)
            events.append(event)
        by_id = {event.task_id: event for event in events}
        assert by_id["task-running"].status == "failed"
        assert by_id["task-running"].summary == "interrupted by server restart"
        assert by_id["task-queued"].status == "completed"
        assert by_id["task-drain"].status == "completed"
        assert events[0].task_id == "task-running"
    finally:
        await manager.stop()


# --- dispatch directory draining ---


@pytest.mark.anyio
async def test_drain_dispatch_dir_starts_valid_and_quarantines_unsafe(
    tmp_path: Path, bus: EventBus
) -> None:
    llm = ScriptedLLM([_final("first done"), _final("second done")])
    manager, _, _, _ = _manager(tmp_path, bus, llm)
    directory = tmp_path / "dispatch"
    try:
        assert isinstance(
            write_dispatch_spec(directory, "bash", "one", 10, task_id="task-1"), Ok
        )
        assert isinstance(
            write_dispatch_spec(directory, "research", "two", 10, task_id="task-2"),
            Ok,
        )
        (directory / "link.json").symlink_to(directory / "task-1.json")
        (directory / "broken.json").write_text("{not json", encoding="utf-8")
        (directory / "missing.json").write_text(
            json.dumps({"task_id": "task-3", "kind": "bash"}), encoding="utf-8"
        )
        (directory / "nested.json").mkdir()

        drained = await manager.drain_dispatch_dir(directory)
        assert isinstance(drained, Ok)
        assert drained.value.spawned == ("task-1", "task-2")
        assert set(drained.value.rejected) == {
            "broken.json",
            "link.json",
            "missing.json",
            "nested.json",
        }
        assert not (directory / "task-1.json").exists()
        assert not (directory / "task-2.json").exists()
        assert not (directory / "broken.json").exists()
        assert not (directory / "missing.json").exists()
        assert not os.path.lexists(directory / "link.json")
        assert (directory / "nested.json").is_dir()

        await manager.wait_all()
        for task_id in ("task-1", "task-2"):
            job = await bus.get_job(task_id)
            assert isinstance(job, Ok)
            assert job.value.status == "completed"
        assert len(llm.calls) == 2
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_drain_dispatch_dir_rejects_symlink_and_fifo_without_hanging(
    tmp_path: Path, bus: EventBus
) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([_final("ok")]))
    directory = tmp_path / "dispatch"
    directory.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(
        json.dumps({"task_id": "escape", "kind": "bash", "prompt": "x"}), "utf-8"
    )
    (directory / "link.json").symlink_to(outside)
    os.mkfifo(directory / "pipe.json")
    try:
        report = await asyncio.wait_for(
            manager.drain_dispatch_dir(directory), timeout=2
        )
        assert isinstance(report, Ok)
        assert report.value.spawned == ()
        assert set(report.value.rejected) == {"link.json", "pipe.json"}
        assert outside.is_file()
        assert not os.path.lexists(directory / "link.json")
        assert not os.path.lexists(directory / "pipe.json")
        assert list(directory.iterdir()) == []
        assert isinstance(await bus.get_job("escape"), Err)
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_drain_keeps_dispatch_file_when_spawn_is_transient(
    tmp_path: Path, bus: EventBus
) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([_final("ok")]))
    directory = tmp_path / "dispatch"
    try:
        assert isinstance(
            write_dispatch_spec(directory, "bash", "later", 10, task_id="task-1"), Ok
        )
        manager.stop_accepting()

        drained = await manager.drain_dispatch_dir(directory)

        assert isinstance(drained, Ok)
        assert drained.value.spawned == ()
        assert drained.value.rejected == ()
        assert (directory / "task-1.json").is_file()
        assert isinstance(await bus.get_job("task-1"), Err)
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_drain_keeps_dispatch_file_on_transient_open_error(
    tmp_path: Path, bus: EventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([_final("retried")]))
    directory = tmp_path / "dispatch"
    assert isinstance(
        write_dispatch_spec(directory, "bash", "later", 10, task_id="task-1"), Ok
    )
    real_open = os.open
    failing = True

    def flaky_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if failing and str(path).endswith(".json"):
            raise OSError(errno.EMFILE, "too many open files")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr("my_agents.sessions.background.os.open", flaky_open)
    try:
        first = await manager.drain_dispatch_dir(directory)
        assert isinstance(first, Ok)
        assert first.value.spawned == ()
        assert first.value.rejected == ()
        assert (directory / "task-1.json").is_file()

        failing = False
        retried = await manager.drain_dispatch_dir(directory)
        assert isinstance(retried, Ok)
        assert retried.value.spawned == ("task-1",)
        assert not (directory / "task-1.json").exists()
        await manager.wait_all()
    finally:
        await manager.stop()

    job = await bus.get_job("task-1")
    assert isinstance(job, Ok)
    assert job.value.status == "completed"


@pytest.mark.anyio
async def test_drain_dispatch_dir_missing_empty_and_invalid(
    tmp_path: Path, bus: EventBus
) -> None:
    manager, _, _, _ = _manager(tmp_path, bus, ScriptedLLM([]))
    try:
        missing = await manager.drain_dispatch_dir(tmp_path / "missing")
        assert isinstance(missing, Ok)
        assert missing.value.spawned == ()
        assert missing.value.rejected == ()

        file_path = tmp_path / "not-a-dir"
        file_path.write_text("x", encoding="utf-8")
        not_dir = await manager.drain_dispatch_dir(file_path)
        assert isinstance(not_dir, Err)
        assert not_dir.error.code == "invalid_dispatch_dir"

        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "linked"
        link.symlink_to(real, target_is_directory=True)
        linked = await manager.drain_dispatch_dir(link)
        assert isinstance(linked, Err)
        assert linked.error.code == "invalid_dispatch_dir"
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_worker_inbox_preserves_single_heading_and_full_summary(
    tmp_path: Path, bus: EventBus
) -> None:
    long_report = "# Survey Report\n\n" + ("detail line\n" * 220)
    assert len(long_report.strip()) > 2000
    llm = ScriptedLLM([_final(long_report), _final("## Findings\nDetails only.")])
    manager, _, _, _ = _manager(tmp_path, bus, llm)
    try:
        assert isinstance(await manager.spawn(_spec(task_id="task-h1")), Ok)
        assert isinstance(await manager.spawn(_spec(task_id="task-h2")), Ok)
        await manager.wait_all()
    finally:
        await manager.stop()

    job_h1 = await bus.get_job("task-h1")
    assert isinstance(job_h1, Ok)
    assert job_h1.value.result_summary == long_report.strip()
    raw_h1 = Path(job_h1.value.inbox_path).read_text(encoding="utf-8")
    assert raw_h1.count("# Survey Report") == 1
    parsed_h1 = parse_note(raw_h1, Path(job_h1.value.inbox_path))
    assert isinstance(parsed_h1, Ok)
    assert parsed_h1.value.body == long_report.strip()

    job_h2 = await bus.get_job("task-h2")
    assert isinstance(job_h2, Ok)
    parsed_h2 = parse_note(
        Path(job_h2.value.inbox_path).read_text(encoding="utf-8"),
        Path(job_h2.value.inbox_path),
    )
    assert isinstance(parsed_h2, Ok)
    assert parsed_h2.value.body == "## Findings\nDetails only."

    events = [
        await asyncio.wait_for(bus.next_event(), timeout=1),
        await asyncio.wait_for(bus.next_event(), timeout=1),
    ]
    by_id = {
        event.task_id: event
        for event in events
        if isinstance(event, WorkerCompletedEvent)
    }
    assert by_id["task-h1"].summary == long_report.strip()
