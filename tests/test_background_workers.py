"""Background worker manager: submission, lifecycle events and in-process tools."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.bus import EventBus, WorkerCompletedEvent
from my_agents.config import SandboxMode, Settings
from my_agents.harness import ToolRegistry
from my_agents.llm import LLMResponse, ToolCall
from my_agents.sandbox import ApprovalGate, BashResult, CuaResult, CuaRunner
from my_agents.sessions import BackgroundWorkerManager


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
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.commands.append(command)
        return BashResult(stdout=f"ran: {command}", stderr="", exit_code=0, timed_out=False, duration_ms=1)


class MountSandbox(FakeSandbox):
    """Container-like sandbox: it reports mounts instead of host paths."""

    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")


class FinalLLM:
    def __init__(self, text: str = "worker done") -> None:
        self.text = text
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(content=self.text, tool_calls=())


class FailingLLM:
    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        raise RuntimeError("llm broke")


async def _wait_job(manager: BackgroundWorkerManager, job_id: str, status: str = "completed"):
    for _ in range(400):
        job = await manager.get_job(job_id)
        if job is not None and job.status == status:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach {status}")


async def _start_manager(
    tmp_path: Path, bus: EventBus, llm=None, cua_runner=None, sandbox=None, sandbox_mode: SandboxMode = "gvisor"
):
    manager = BackgroundWorkerManager(
        bus,
        _settings(tmp_path, sandbox_mode),
        llm or FinalLLM(),
        sandbox or FakeSandbox(),
        cua_runner=cua_runner,
    )
    await manager.start()
    return manager


@pytest.mark.anyio
async def test_submit_general_completes_without_inbox(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus)
    try:
        job = await manager.submit("general", "do work")
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert done.result_summary == "worker done"
        assert done.inbox_path == ""
        assert not (tmp_path / "workspace" / "00_inbox").exists()

        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert (event.task_id, event.kind, event.status) == (job.job_id, "general", "completed")
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_cua_uses_runner(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner(auto_approve=True))
    try:
        job = await manager.submit("cua", "open browser", timeout_sec=30)
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert "CUA stub" in done.result_summary
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_validates_timeout_per_call(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner(auto_approve=True))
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
async def test_cua_job_timeout_is_applied_per_call(tmp_path: Path, bus: EventBus) -> None:
    async def slow(action):
        await asyncio.sleep(30)
        return CuaResult(output="too late")

    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner(backend=slow, auto_approve=True))
    try:
        job = await manager.submit("cua", "click", timeout_sec=1)
        done = await _wait_job(manager, job.job_id, status="failed")

        assert "TimeoutError" in done.result_summary
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_failed_worker_sets_failed_status_and_event(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, llm=FailingLLM())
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
async def test_worker_prompt_uses_sandbox_paths_over_sandbox_mode(tmp_path: Path, bus: EventBus) -> None:
    llm = FinalLLM()
    # settings say local_dev, the injected sandbox reports mounts: the sandbox wins.
    manager = await _start_manager(tmp_path, bus, llm=llm, sandbox=MountSandbox(), sandbox_mode="local_dev")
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
async def test_worker_prompt_falls_back_to_settings_without_sandbox_paths(tmp_path: Path, bus: EventBus) -> None:
    llm = FinalLLM()
    manager = await _start_manager(tmp_path, bus, llm=llm, sandbox_mode="local_dev")
    try:
        job = await manager.submit("general", "do work")
        await _wait_job(manager, job.job_id)

        system = llm.calls[0][0]["content"]
        assert f"Workspace: {tmp_path / 'workspace'}" in system
        assert "dispatch_worker" not in system
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_get_and_list_jobs(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus)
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
async def test_register_tools_dispatches_worker_and_cua(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner(auto_approve=True))
    try:
        registry = ToolRegistry()
        manager.register_tools(registry)

        assert registry.has("dispatch_worker")
        assert registry.has("run_cua")
        spec = next(t["function"] for t in registry.get_tool_specs() if t["function"]["name"] == "dispatch_worker")
        assert "task_id" not in spec["parameters"]["properties"]
        assert spec["parameters"]["properties"]["kind"]["enum"] == ["general", "cua"]
        with pytest.raises(ValueError, match="automatically"):
            await registry.execute("dispatch_worker", {"kind": "general", "prompt": "hi", "task_id": "chosen"})
        with pytest.raises(ValueError, match="metadata"):
            await registry.execute("dispatch_worker", {"kind": "general", "prompt": "hi", "metadata": {}})
        cua_job = await manager.submit("cua", "click", timeout_sec=30, metadata={"approval": "block"})
        await _wait_job(manager, cua_job.job_id, status="failed")

        payload = json.loads(await registry.execute("dispatch_worker", {"kind": "general", "prompt": "hi"}))
        assert payload["status"] == "queued"
        await _wait_job(manager, payload["job_id"])

        output = await registry.execute("run_cua", {"prompt": "click", "timeout_sec": 30})
        assert "CUA stub" in output
    finally:
        await manager.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
async def test_worker_status_observer_is_isolated(tmp_path: Path, bus: EventBus, status: str) -> None:
    class BlockingLLM:
        async def chat(self, messages, tools=None):
            await asyncio.Event().wait()

    llms = {"completed": FinalLLM(), "failed": FailingLLM(), "cancelled": BlockingLLM()}
    manager = await _start_manager(tmp_path, bus, llm=llms[status])
    seen = []

    def observe(job, state):
        seen.append((job.job_id, job.status, state))
        raise RuntimeError("lost client")

    manager.on_status = observe
    job = await manager.submit("general", "test")
    await manager.stop()
    assert seen == [(job.job_id, "running", "running"), (job.job_id, status, status)]
    assert (await _wait_job(manager, job.job_id, status)).status == status


class ComputerWorker:
    async def chat(self, messages, tools=None):
        assert tools is not None
        assert {tool["function"]["name"] for tool in tools} == {"execute_bash", "run_cua"}
        if messages[-1]["role"] == "tool":
            return LLMResponse(messages[-1]["content"], ())
        return LLMResponse("", (ToolCall("screen", "run_cua", {"prompt": messages[-1]["content"], "timeout_sec": 30}),))


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_parent_can_stop_one_worker_during_approval(tmp_path: Path, bus: EventBus, monkeypatch, approved: bool):
    gate = ApprovalGate(bus)
    actions = []

    async def backend(action):
        actions.append(action.task_id)
        return CuaResult(output="done")

    now = 50.0
    monkeypatch.setattr("my_agents.sessions.background.monotonic", lambda: now)
    manager = await _start_manager(tmp_path, bus, llm=ComputerWorker(), cua_runner=CuaRunner(gate, backend))
    parent = ToolRegistry()
    manager.register_tools(parent)
    try:
        first = json.loads(await parent.execute("dispatch_worker", {"prompt": "first"}))["job_id"]
        now += 3
        second = json.loads(await parent.execute("dispatch_worker", {"prompt": "second"}))["job_id"]
        now += 2
        running = await parent.execute("list_workers", {})
        assert {job["job_id"]: job["elapsed_sec"] for job in running} == {first: 5, second: 2}
        assert all(job["kind"] == "general" for job in running)
        assert (await bus.get_job(first)).payload["timeout_sec"] is None
        requests = {request.task_id: request.request_id for request in gate.pending_requests()}
        assert set(requests) == {first, second}
        assert actions == []

        assert await parent.execute("stop_worker", {"job_id": first}) == {"job_id": first, "status": "cancelled"}
        assert (await bus.get_job(first)).status == "cancelled"
        assert not gate.resolve(requests[first], True)
        assert [job["job_id"] for job in await parent.execute("list_workers", {})] == [second]
        assert gate.resolve(requests[second], approved)
        result = await _wait_job(manager, second)
        assert actions == ([second] if approved else [])
        assert result.result_summary == ("done" if approved else "PermissionError: CUA action denied")
        assert await parent.execute("list_workers", {}) == []
        assert (await parent.execute("stop_worker", {"job_id": second}))["status"] == "not_running"
        assert (await bus.get_job(second)).status == "completed"
    finally:
        await manager.stop()
