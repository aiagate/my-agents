"""Background worker manager: submission, lifecycle events and in-process tools."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from mcp_server import write_mcp_server
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel

from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.mac_calendar import calendar_tools
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import SandboxMode, Settings
from my_agents.events import EventBus, WorkerCompletedEvent
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalGate
from my_agents.scheduling import AgentScheduler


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
    sandbox=None,
    sandbox_mode: SandboxMode = "gvisor",
    approval_gate: ApprovalGate | None = None,
):
    manager = BackgroundWorkerManager(
        bus.publish,
        AgentHarness(_settings(tmp_path, sandbox_mode), sandbox or FakeSandbox()),
        llm or ScriptedModel([reply("worker done")]),
        jobs=store,
        approval_gate=approval_gate,
    )
    await manager.start()
    return manager


@pytest.mark.anyio
async def test_submit_completes_without_inbox(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store)
    try:
        job = await manager.submit("do work")
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert done.result_summary == "worker done"
        assert not (tmp_path / "workspace" / "raw").exists()

        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert (event.task_id, event.status) == (job.job_id, "completed")
    finally:
        await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("enabled", [False, True])
async def test_worker_calendar_tools(tmp_path: Path, bus: EventBus, store: SQLiteJobStore, mocker, enabled):
    settings = _settings(tmp_path).model_copy(update={"mac_calendar_enabled": enabled})
    read = mocker.patch("my_agents.agents.harness.mac_calendar._run", return_value="[]")
    replies = [reply("done")]
    if enabled:
        replies.insert(0, reply("", [call("read", "get_calendar_events", {"day": "2026-12-19", "timeout_sec": 7})]))
    llm = ScriptedModel(replies)
    manager = BackgroundWorkerManager(bus.publish, AgentHarness(settings, FakeSandbox()), llm, jobs=store)
    await manager.start()
    try:
        job = await manager.submit("Check calendar")
        await _wait_job(manager, job.job_id)
        names = {tool.name for tool in llm.respond.await_args_list[0].kwargs["tools"]}
        expected = set(calendar_tools().tools)
        if enabled:
            assert expected <= names
            read.assert_called_once()
            assert read.call_args.args[0]["day"] == "2026-12-19"
            assert read.call_args.args[1] == 7
        else:
            assert names.isdisjoint(expected)
            read.assert_not_called()
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_worker_schedules_task_with_shared_scheduler(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    scheduler = AgentScheduler(bus.publish)
    scheduler.start()
    llm = ScriptedModel(
        [
            reply(
                "",
                [
                    call(
                        "schedule",
                        "schedule_task",
                        {"task": {"job_id": "worker-task", "prompt": "check things", "hour": 7, "minute": 15}},
                    )
                ],
            ),
            reply("scheduled", ()),
        ]
    )
    manager = BackgroundWorkerManager(
        bus.publish,
        AgentHarness(_settings(tmp_path), FakeSandbox(), scheduler=scheduler),
        llm,
        jobs=store,
    )
    try:
        await manager.start()
        job = await manager.submit("schedule it")
        done = await _wait_job(manager, job.job_id)

        assert done.result_summary == "scheduled"
        [scheduled] = scheduler.list_jobs(builtin=False)
        assert (scheduled.id, scheduled.args[2]) == ("worker-task", "check things")
        assert "Use schedule_task" in llm.calls[0][0]["content"]
    finally:
        await manager.stop()
        scheduler.stop()


@pytest.mark.anyio
async def test_mcp_tools_reach_worker(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    script = write_mcp_server(tmp_path / "mcp-server.py")
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps({"mcpServers": {"srv": {"command": sys.executable, "args": [str(script)]}}}),
        encoding="utf-8",
    )
    settings = _settings(tmp_path).model_copy(update={"mcp_config_path": config})
    llm = ScriptedModel([reply("worker done")])
    manager = BackgroundWorkerManager(
        bus.publish,
        AgentHarness(settings, FakeSandbox()),
        llm,
        jobs=store,
    )
    await manager.start()
    try:
        job = await manager.submit("do work")
        await _wait_job(manager, job.job_id)

        call_args = llm.respond.await_args
        assert call_args is not None
        names = {tool.name for tool in call_args.kwargs["tools"]}
        assert {"srv_echo", "srv_ping", "srv_hidden"} <= names
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_validates_timeout_per_call(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store)
    try:
        # No fixed ceiling: any positive integer is accepted.
        job = await manager.submit("open browser", timeout_sec=86_400 * 7)
        assert (await _wait_job(manager, job.job_id)).status == "completed"
        assert (await manager.submit("no deadline")).payload["timeout_sec"] is None
        for bad in (0, -5, True):
            with pytest.raises(ValueError):
                await manager.submit("open browser", timeout_sec=bad)  # type: ignore[arg-type]
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_job_timeout_is_applied(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    async def slow(messages, info):
        await asyncio.sleep(30)
        return reply("too late")

    manager = await _start_manager(tmp_path, bus, store, llm=FunctionModel(slow))
    try:
        job = await manager.submit("click", timeout_sec=1)
        done = await _wait_job(manager, job.job_id, status="failed")

        assert "TimeoutError" in done.result_summary
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_failed_worker_sets_failed_status_and_event(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, llm=ScriptedModel([RuntimeError("llm broke")]))
    try:
        job = await manager.submit("boom")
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
        job = await manager.submit("do work")
        await _wait_job(manager, job.job_id)

        system = llm.calls[0][0]["content"]
        assert "Workspace: /workspace" in system
        assert "Obsidian Vault: /vault" in system
        assert str(tmp_path / "workspace") not in system
        assert "dispatch_worker" not in system
        assert "context.json" not in system
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_worker_prompt_uses_sandbox_host_paths(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    llm = ScriptedModel([reply("worker done")])
    sandbox = FakeSandbox(tmp_path / "workspace", tmp_path / "vault")
    manager = await _start_manager(tmp_path, bus, store, llm=llm, sandbox=sandbox, sandbox_mode="local_dev")
    try:
        job = await manager.submit("do work")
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
        job = await manager.submit("one", task_id="job-1")
        assert job.job_id == "job-1"
        await _wait_job(manager, "job-1")

        assert await manager.get_job("job-1") is not None
        assert await manager.get_job("missing") is None

        assert [j.job_id for j in await manager.list_jobs()] == ["job-1"]
        assert [j.job_id for j in await manager.list_jobs(status="completed")] == ["job-1"]
        assert await manager.list_jobs(status="failed") == []

    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_resuming_dedupe_only_reuses_matching_jobs(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store, llm=ScriptedModel([reply("worker done")] * 3))
    try:
        parent = store.checkpoint("turn:parent")
        parent.save(resuming=True)
        base = {"parent": parent.owner, "timeout_sec": 10}
        await store.create_job("failed", {**base, "prompt": "work", "dispatch_id": "old"}, status="failed")
        await store.create_job("done", {**base, "prompt": "same", "dispatch_id": "done"}, status="completed")
        await store.create_job("other-timeout", {**base, "prompt": "timeout", "timeout_sec": 20}, status="completed")
        await store.create_job("running", {**base, "prompt": "active", "dispatch_id": "active"}, status="running")
        with parent.activate():
            assert (await manager.submit("active", timeout_sec=10, dispatch_id="different")).job_id == "running"
            assert (await manager.submit("other", timeout_sec=10, dispatch_id="done")).job_id == "done"
            assert (await manager.submit("work", timeout_sec=10, dispatch_id="old")).job_id == "failed"
            retried = await manager.submit("work", timeout_sec=10, dispatch_id="new")
            assert retried.job_id not in {"failed", "done"}
            new_timeout = await manager.submit("timeout", timeout_sec=30, dispatch_id="new-timeout")
            assert new_timeout.job_id not in {"other-timeout", "failed", "done"}
    finally:
        await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("initial", ["running", "completed"])
async def test_restart_finish_notifies_once_and_publishes_pending_completion(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore, initial: Literal["running", "completed"]
) -> None:
    event = WorkerCompletedEvent(task_id="job", status="completed", summary="saved")
    await store.create_job("job", {"prompt": "work", "timeout_sec": None}, status=initial)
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
async def test_register_tools_dispatches_worker(tmp_path: Path, bus: EventBus, store: SQLiteJobStore) -> None:
    manager = await _start_manager(tmp_path, bus, store)
    try:
        llm = ScriptedModel(
            [
                reply("", [call("bad", "dispatch_worker", {"prompt": "hi", "task_id": "chosen"})]),
                reply("", [call("worker", "dispatch_worker", {"prompt": "hi"})]),
                reply("done"),
            ]
        )
        agent = Agent(llm, toolsets=[manager.toolset(), manager.harness.tools()])
        await agent.run("delegate")
        assert "task_id" in llm.calls[1][-1]["content"]
        assert await manager.get_job("chosen") is None
        payload = json.loads(llm.calls[2][-1]["content"])
        assert payload["status"] == "queued"
        await _wait_job(manager, payload["job_id"])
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
    job = await manager.submit("test")
    if status != "cancelled":
        await _wait_job(manager, job.job_id, status)
    else:
        await manager.stop_worker(job.job_id)
    await manager.stop()
    assert seen == [(job.job_id, "running", "running"), (job.job_id, status, status)]
    assert (await _wait_job(manager, job.job_id, status)).status == status


async def approval_worker(messages, info):
    last = messages[-1].parts[-1]
    if last.part_kind == "tool-return":
        return reply("approved" if info.function_tools else "denied")
    assert {t.name for t in info.function_tools} == {"execute_bash", "view_media", "request_approval"}
    return reply("", [call("ask", "request_approval", {"action": "click"})])


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_parent_can_stop_one_worker_during_approval(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore, monkeypatch, approved: bool
):
    gate = ApprovalGate()
    now = 50.0
    monkeypatch.setattr("my_agents.agents.worker.manager.monotonic", lambda: now)
    manager = await _start_manager(tmp_path, bus, store, llm=FunctionModel(approval_worker), approval_gate=gate)
    try:
        first = (await manager.submit("first")).job_id
        now += 3
        second = (await manager.submit("second")).job_id
        now += 2
        running = await manager.running_workers()
        assert {job["job_id"]: job["elapsed_sec"] for job in running} == {first: 5, second: 2}
        assert all("kind" not in job for job in running)
        assert {job["job_id"]: job["prompt"] for job in running} == {first: "first", second: "second"}
        assert (await store.get_job(first)).payload["timeout_sec"] is None
        async with asyncio.timeout(3):
            while len(gate.pending_requests()) < 2:
                await asyncio.sleep(0.01)
        requests = {request.task_id: request.request_id for request in gate.pending_requests()}
        assert set(requests) == {first, second}

        assert await manager.stop_worker(first) == {"job_id": first, "status": "cancelled"}
        assert (await store.get_job(first)).status == "cancelled"
        assert not gate.resolve(requests[first], True)
        assert [job["job_id"] for job in await manager.running_workers()] == [second]
        assert gate.resolve(requests[second], approved)
        result = await _wait_job(manager, second)
        assert result.result_summary == ("approved" if approved else "denied")
        assert await manager.running_workers() == []
        assert (await manager.stop_worker(second))["status"] == "not_running"
        assert (await store.get_job(second)).status == "completed"
    finally:
        await manager.stop()
