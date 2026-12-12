"""Background worker manager: submission, lifecycle events and in-process tools."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.bus import EventBus, WorkerCompletedEvent
from my_agents.config import Settings
from my_agents.harness import ToolRegistry
from my_agents.llm import LLMResponse
from my_agents.sandbox import BashResult, CuaRunner
from my_agents.sessions import BackgroundWorkerManager


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
    )


class FakeSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        self.commands.append(command)
        return BashResult(stdout=f"ran: {command}", stderr="", exit_code=0, timed_out=False, duration_ms=1)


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


async def _start_manager(tmp_path: Path, bus: EventBus, llm=None, cua_runner=None):
    manager = BackgroundWorkerManager(
        bus,
        _settings(tmp_path),
        llm or FinalLLM(),
        FakeSandbox(),
        cua_runner=cua_runner,
    )
    await manager.start()
    return manager


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["bash", "research"])
async def test_submit_chat_kinds_complete_without_inbox(tmp_path: Path, bus: EventBus, kind: str) -> None:
    manager = await _start_manager(tmp_path, bus)
    try:
        job = await manager.submit(kind, "do work")
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert done.result_summary == "worker done"
        assert done.inbox_path == ""
        assert not (tmp_path / "workspace" / "00_inbox").exists()

        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert (event.task_id, event.kind, event.status) == (job.job_id, kind, "completed")
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_submit_cua_uses_runner(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner())
    try:
        job = await manager.submit("cua", "open browser")
        done = await _wait_job(manager, job.job_id)

        assert done.status == "completed"
        assert "CUA stub" in done.result_summary
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_failed_worker_sets_failed_status_and_event(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus, llm=FailingLLM())
    try:
        job = await manager.submit("bash", "boom")
        done = await _wait_job(manager, job.job_id, status="failed")

        assert done.result_summary.startswith("RuntimeError: llm broke")
        event = await asyncio.wait_for(bus.next_event(), timeout=2)
        assert isinstance(event, WorkerCompletedEvent)
        assert event.status == "failed"
        assert event.task_id == job.job_id
    finally:
        await manager.stop()


@pytest.mark.anyio
async def test_get_and_list_jobs(tmp_path: Path, bus: EventBus) -> None:
    manager = await _start_manager(tmp_path, bus)
    try:
        job = await manager.submit("bash", "one", task_id="job-1")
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
    manager = await _start_manager(tmp_path, bus, cua_runner=CuaRunner())
    try:
        registry = ToolRegistry()
        manager.register_tools(registry)

        assert registry.has("dispatch_worker")
        assert registry.has("run_cua")

        payload = json.loads(await registry.execute("dispatch_worker", {"kind": "bash", "prompt": "hi"}))
        assert payload["status"] == "queued"
        await _wait_job(manager, payload["job_id"])

        output = await registry.execute("run_cua", {"prompt": "click"})
        assert "CUA stub" in output
    finally:
        await manager.stop()
