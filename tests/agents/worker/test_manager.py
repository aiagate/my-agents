"""Background worker manager: submission, lifecycle events and in-process tools."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel

from my_agents.agents.harness import AgentHarness
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import SandboxMode, Settings
from my_agents.events import EventBus, WorkerCompletedEvent
from my_agents.execution import BashResult, CuaResult, CuaRunner
from my_agents.execution.approval import ApprovalGate


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


def _settings(tmp_path: Path, sandbox_mode: SandboxMode = "gvisor") -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
        sandbox_mode=sandbox_mode,
    )


class FakeSandbox:
    def __init__(self, workspace: Path = Path("/workspace"), vault: Path | None = Path("/vault")) -> None:
        self.commands: list[str] = []
        self.agent_workspace_path = workspace
        self.agent_vault_path = vault

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.commands.append(command)
        return BashResult(stdout=f"ran: {command}", stderr="", exit_code=0, timed_out=False, duration_ms=1)


class MountSandbox(FakeSandbox):
    """Container-like sandbox: it reports mounts instead of host paths."""

    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")


async def _fake_cua(action):
    return CuaResult(output=f"CUA ran: {action.prompt}")


async def _wait_job(manager: BackgroundWorkerManager, job_id: str, status: str = "completed"):
    for _ in range(400):
        job = await manager.get_job(job_id)
        if job is not None and job.status == status:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach {status}")


async def _start_manager(
    tmp_path: Path,
    bus: EventBus,
    store: SQLiteJobStore,
    llm=None,
    cua_runner=None,
    sandbox=None,
    sandbox_mode: SandboxMode = "gvisor",
):
    manager = BackgroundWorkerManager(
        bus.publish,
        AgentHarness(_settings(tmp_path, sandbox_mode), sandbox or FakeSandbox(), cua=cua_runner),
        llm or ScriptedModel([reply("worker done")]),
        jobs=store,
    )
    await manager.start()
    return manager


@pytest.mark.anyio
async def test_submit_general_completes_without_inbox(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store)
    try:
        job = await manager.submit("general", "do work")
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert done.result_summary == "worker done"
        assert not (tmp_path / "workspace" / "00_inbox").exists()

        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert (event.task_id, event.kind, event.status) == (job.job_id, "general", "completed")
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_cua_uses_runner(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, cua_runner=CuaRunner(None, _fake_cua, auto_approve=True))
    try:
        job = await manager.submit("cua", "open browser", timeout_sec=30)
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert done.result_summary == "CUA ran: open browser"
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_validates_timeout_per_call(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, cua_runner=CuaRunner(None, _fake_cua, auto_approve=True))
    try:
        # No fixed ceiling: any positive integer is accepted.
        job = await manager.submit("cua", "open browser", timeout_sec=86_400 * 7)
        assert (await _wait_job(manager, job.job_id)).status == "completed"

        with pytest.raises(ValueError):
            await manager.submit("cua", "open browser")
        for bad in (0, -5, True):
            with pytest.raises(ValueError):
                await manager.submit("cua", "open browser", timeout_sec=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await manager.submit("general", "hi", timeout_sec=0)
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_cua_job_timeout_is_applied_per_call(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    async def slow(action):
        await asyncio.sleep(30)
        return CuaResult(output="too late")

    manager = await _start_manager(tmp_path, bus, store, cua_runner=CuaRunner(None, slow, auto_approve=True))
    try:
        job = await manager.submit("cua", "click", timeout_sec=1)
        done = await _wait_job(manager, job.job_id, status="failed")

        assert "TimeoutError" in done.result_summary
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_failed_worker_sets_failed_status_and_event(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, llm=ScriptedModel([RuntimeError("llm broke")]))
    try:
        job = await manager.submit("general", "boom")
        done = await _wait_job(manager, job.job_id, status="failed")

        assert done.result_summary.startswith("RuntimeError: llm broke")
        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert event.status == "failed"
        assert event.task_id == job.job_id
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_worker_prompt_uses_sandbox_paths_over_sandbox_mode(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    llm = ScriptedModel([reply("worker done")])
    # settings say local_dev, the injected sandbox reports mounts: the sandbox wins.
    manager = await _start_manager(tmp_path, bus, store, llm=llm, sandbox=MountSandbox(), sandbox_mode="local_dev")
    try:
        job = await manager.submit("general", "do work")
        await _wait_job(manager, job.job_id)

        system = llm.calls[0][0]["content"]
        assert "Workspace: /workspace" in system
        assert "Obsidian Vault: /vault" in system
        assert str(tmp_path / "workspace") not in system
        assert "dispatch_worker" not in system
        assert "history.json" not in system
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_worker_prompt_uses_sandbox_host_paths(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    llm = ScriptedModel([reply("worker done")])
    sandbox = FakeSandbox(tmp_path / "workspace", tmp_path / "vault")
    manager = await _start_manager(tmp_path, bus, store, llm=llm, sandbox=sandbox, sandbox_mode="local_dev")
    try:
        job = await manager.submit("general", "do work")
        await _wait_job(manager, job.job_id)

        system = llm.calls[0][0]["content"]
        assert f"Workspace: {tmp_path / 'workspace'}" in system
        assert f"Obsidian Vault: {tmp_path / 'vault'}" in system
        assert "dispatch_worker" not in system
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_get_and_list_jobs(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store)
    try:
        job = await manager.submit("general", "one", task_id="job-1")
        assert job.job_id == "job-1"
        await _wait_job(manager, "job-1")

        assert await manager.get_job("job-1") is not None
        assert await manager.get_job("missing") is None

        assert [j.job_id for j in await manager.list_jobs()] == ["job-1"]
        assert [j.job_id for j in await manager.list_jobs(status="completed")] == ["job-1"]
        assert await manager.list_jobs(status="failed") == []

        with pytest.raises(ValueError):
            await manager.submit("unknown", "x")
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_resuming_dedupe_only_reuses_matching_jobs(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, llm=ScriptedModel([reply("worker done")] * 3))
    try:
        parent = store.checkpoint("turn:parent")
        parent.save(resuming=True)
        base = {"parent": parent.owner, "timeout_sec": 10}
        await store.create_job("failed", "general", {**base, "prompt": "work", "dispatch_id": "old"}, status="failed")
        await store.create_job("done", "general", {**base, "prompt": "same", "dispatch_id": "done"}, status="completed")
        await store.create_job(
            "other-timeout", "general", {**base, "prompt": "timeout", "timeout_sec": 20}, status="completed"
        )
        await store.create_job(
            "running", "general", {**base, "prompt": "active", "dispatch_id": "active"}, status="running"
        )
        with parent.activate():
            assert (
                await manager.submit("general", "active", timeout_sec=10, dispatch_id="different")
            ).job_id == "running"
            assert (await manager.submit("general", "other", timeout_sec=10, dispatch_id="done")).job_id == "done"
            assert (await manager.submit("general", "work", timeout_sec=10, dispatch_id="old")).job_id == "failed"
            retried = await manager.submit("general", "work", timeout_sec=10, dispatch_id="new")
            assert retried.job_id not in {"failed", "done"}
            new_timeout = await manager.submit("general", "timeout", timeout_sec=30, dispatch_id="new-timeout")
            assert new_timeout.job_id not in {"other-timeout", "failed", "done"}
    finally:
        await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("initial", ["running", "completed"])
async def test_restart_finish_notifies_once_and_publishes_pending_completion(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore, initial: Literal["running", "completed"]
) -> None:
    event = WorkerCompletedEvent(task_id="job", kind="general", status="completed", summary="saved")
    await store.create_job("job", "general", {"prompt": "work", "timeout_sec": None}, status=initial)
    store.checkpoint("job").save(completion=event.model_dump())
    manager = BackgroundWorkerManager(
        bus.publish,
        AgentHarness(_settings(tmp_path), FakeSandbox()),
        ScriptedModel([]),
        jobs=store,
    )
    seen = []
    manager.on_status = lambda job, status: seen.append((job.job_id, status))
    try:
        await manager.start()
        assert seen == ([("job", "completed")] if initial == "running" else [])
        assert store.checkpoint("job").data == {}
        published = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert published.event_id == event.event_id
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_register_tools_dispatches_worker_and_cua(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, cua_runner=CuaRunner(None, _fake_cua, auto_approve=True))
    try:
        llm = ScriptedModel(
            [
                reply("", [call("bad", "dispatch_worker", {"prompt": "hi", "task_id": "chosen"})]),
                reply(
                    "",
                    [
                        call("worker", "dispatch_worker", {"prompt": "hi"}),
                        call("act", "run_cua", {"prompt": "click", "timeout_sec": 30}),
                    ],
                ),
                reply("done"),
            ]
        )
        agent = Agent(llm, toolsets=[manager.toolset(), manager.harness.tools()])
        await agent.run("delegate")
        assert "task_id" in llm.calls[1][-1]["content"]
        assert await manager.get_job("chosen") is None
        payload = json.loads(llm.calls[2][-2]["content"])
        assert payload["status"] == "queued"
        await _wait_job(manager, payload["job_id"])
        assert "CUA ran: click" in llm.calls[2][-1]["content"]
        with pytest.raises(ValueError, match="metadata"):
            await manager.submit("general", "hi", metadata={})
        cua_job = await manager.submit("cua", "click", timeout_sec=30, metadata={"approval": "block"})
        await _wait_job(manager, cua_job.job_id, status="failed")
    finally:
        await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
async def test_worker_status_observer_is_isolated(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore, status: str
) -> None:
    async def block(messages, info):
        await asyncio.Event().wait()

    llms = {
        "completed": ScriptedModel([reply("worker done")]),
        "failed": ScriptedModel([RuntimeError("llm broke")]),
        "cancelled": FunctionModel(block),
    }
    manager = await _start_manager(tmp_path, bus, store, llm=llms[status])
    seen = []

    def observe(job, state):
        seen.append((job.job_id, job.status, state))
        raise RuntimeError("lost client")

    manager.on_status = observe
    job = await manager.submit("general", "test")
    if status != "cancelled":
        await _wait_job(manager, job.job_id, status)
    else:
        await manager.stop_worker(job.job_id)
    await manager.stop()
    assert seen == [(job.job_id, "running", "running"), (job.job_id, status, status)]
    assert (await _wait_job(manager, job.job_id, status)).status == status


async def computer_worker(messages, info):
    last = messages[-1].parts[-1]
    if last.part_kind == "tool-return":
        if last.content == "PermissionError: CUA action denied":
            assert not info.function_tools
        return reply(last.content)
    assert {t.name for t in info.function_tools} == {"execute_bash", "run_cua"}
    return reply("", [call("screen", "run_cua", {"prompt": last.content, "timeout_sec": 30})])


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_parent_can_stop_one_worker_during_approval(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore, monkeypatch, approved: bool
):
    gate = ApprovalGate(bus.publish)
    actions = []

    async def backend(action):
        actions.append(action.task_id)
        return CuaResult(output="done")

    now = 50.0
    monkeypatch.setattr("my_agents.agents.worker.manager.monotonic", lambda: now)
    manager = await _start_manager(
        tmp_path, bus, store, llm=FunctionModel(computer_worker), cua_runner=CuaRunner(gate, backend)
    )
    try:
        first = (await manager.submit("general", "first")).job_id
        now += 3
        second = (await manager.submit("general", "second")).job_id
        now += 2
        running = await manager.running_workers()
        assert {job["job_id"]: job["elapsed_sec"] for job in running} == {first: 5, second: 2}
        assert all(job["kind"] == "general" for job in running)
        assert (await store.get_job(first)).payload["timeout_sec"] is None
        async with asyncio.timeout(3):
            while len(gate.pending_requests()) < 2:
                await asyncio.sleep(0.01)
        requests = {request.task_id: request.request_id for request in gate.pending_requests()}
        assert set(requests) == {first, second}
        assert actions == []

        assert await manager.stop_worker(first) == {"job_id": first, "status": "cancelled"}
        assert (await store.get_job(first)).status == "cancelled"
        assert not gate.resolve(requests[first], True)
        assert [job["job_id"] for job in await manager.running_workers()] == [second]
        assert gate.resolve(requests[second], approved)
        result = await _wait_job(manager, second)
        assert actions == ([second] if approved else [])
        assert result.result_summary == ("done" if approved else "PermissionError: CUA action denied")
        assert await manager.running_workers() == []
        assert (await manager.stop_worker(second))["status"] == "not_running"
        assert (await store.get_job(second)).status == "completed"
    finally:
        await manager.stop()
