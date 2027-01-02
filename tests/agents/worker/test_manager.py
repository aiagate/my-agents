"""Background worker manager: submission, lifecycle events and in-process tools."""

import asyncio
import base64
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import pytest
from mcp_server import write_mcp_server
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.function import FunctionModel

from my_agents.agents.conversation.history import model_history
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.mac_calendar import calendar_tools
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import SandboxMode, Settings
from my_agents.events import EventBus, WorkerCompletedEvent
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalGate
from my_agents.scheduling import AgentScheduler
from my_agents.screenshot_keys import screenshot_key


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
async def test_worker_lists_updates_and_deletes_shared_schedule(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    from my_agents.scheduling import DailySchedule

    scheduler = AgentScheduler(bus.publish)
    scheduler.start()
    scheduler.save_schedule(
        DailySchedule(job_id="worker-task", prompt="old instruction", hour=7), replace_existing=False
    )
    llm = ScriptedModel(
        [
            reply("", [call("list", "list_scheduled_tasks", {})]),
            reply("", [call("update", "update_scheduled_task", {"task": {"job_id": "worker-task", "prompt": "new"}})]),
            reply("", [call("delete", "delete_scheduled_task", {"job_id": "worker-task"})]),
            reply("done", ()),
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
        job = await manager.submit("manage schedule")
        done = await _wait_job(manager, job.job_id)

        assert done.result_summary == "done"
        tool_results = [message["content"] for message in llm.calls[-1] if message["role"] == "tool"]
        assert any('"prompt":"old instruction"' in content for content in tool_results)
        assert any('"updated":true' in content and '"prompt":"new"' in content for content in tool_results)
        assert any('"removed":true' in content for content in tool_results)
        assert scheduler.list_jobs(builtin=False) == []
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
    assert {t.name for t in info.function_tools} == {
        "execute_bash",
        "view_media",
        "view_cua_screenshot",
        "request_approval",
    }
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


def _worker_png(tag: bytes) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + tag


def _worker_pair(index: int, raw: bytes) -> list[dict[str, Any]]:
    block = {
        "kind": "binary",
        "data": base64.urlsafe_b64encode(raw).decode(),
        "media_type": "image/png",
        "vendor_metadata": None,
        "identifier": "dummy",
    }
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": "cua_get_window_state", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": f"call-{index}",
            "content": json.dumps([block, f"text-{index}"], ensure_ascii=False, separators=(",", ":")),
        },
    ]


def _worker_history(images: list[bytes]) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = [{"role": "user", "content": "inspect screenshots"}]
    for index, raw in enumerate(images):
        history.extend(_worker_pair(index, raw))
    return history


async def _seed_worker_job(store: SQLiteJobStore, job_id: str, images: list[bytes]) -> None:
    await store.create_job(job_id, {"prompt": "inspect", "timeout_sec": None}, status="running")
    messages = model_history(_worker_history(images))
    store.checkpoint(job_id).save(messages=ModelMessagesTypeAdapter.dump_json(messages).decode())


@pytest.mark.anyio
async def test_worker_recalls_own_hidden_cua_image_only_for_next_request(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    images = [_worker_png(f"worker-{index}".encode()) for index in range(10)]
    first_key = screenshot_key("image/png", images[0])
    second_key = screenshot_key("image/png", images[1])
    await _seed_worker_job(store, "job-recall", images)
    llm = ScriptedModel(
        [
            reply("", (call("r1", "view_cua_screenshot", {"key": first_key, "timeout_sec": 5}),)),
            reply("", (call("r2", "view_cua_screenshot", {"key": second_key, "timeout_sec": 5}),)),
            reply("worker saw both"),
        ]
    )
    manager = BackgroundWorkerManager(bus.publish, AgentHarness(_settings(tmp_path), FakeSandbox()), llm, jobs=store)
    job = await store.get_job("job-recall")
    await manager._run(job)

    assert (await store.get_job("job-recall")).result_summary == "worker saw both"
    first_b64 = base64.urlsafe_b64encode(images[0]).decode()
    second_b64 = base64.urlsafe_b64encode(images[1]).decode()
    initial = json.dumps(llm.calls[0], ensure_ascii=False)
    assert first_b64 not in initial and second_b64 not in initial
    assert first_key in initial
    after_first = json.dumps(llm.calls[1], ensure_ascii=False)
    assert first_b64 in after_first and second_b64 not in after_first
    after_second = json.dumps(llm.calls[2], ensure_ascii=False)
    assert second_b64 in after_second and first_b64 not in after_second


@pytest.mark.anyio
async def test_worker_recall_rejects_another_jobs_image_and_uses_its_own(
    tmp_path: Path, bus: EventBus, store: SQLiteJobStore
) -> None:
    own_images = [_worker_png(f"own-{index}".encode()) for index in range(10)]
    other_image = _worker_png(b"other-job-secret")
    own_key = screenshot_key("image/png", own_images[0])
    other_key = screenshot_key("image/png", other_image)
    await _seed_worker_job(store, "job-own", own_images)
    await _seed_worker_job(store, "job-other", [other_image])
    llm = ScriptedModel(
        [
            reply("", (call("other", "view_cua_screenshot", {"key": other_key, "timeout_sec": 5}),)),
            reply("", (call("own", "view_cua_screenshot", {"key": own_key, "timeout_sec": 5}),)),
            reply("only own image"),
        ]
    )
    manager = BackgroundWorkerManager(bus.publish, AgentHarness(_settings(tmp_path), FakeSandbox()), llm, jobs=store)
    await manager._run(await store.get_job("job-own"))

    other_b64 = base64.urlsafe_b64encode(other_image).decode()
    own_b64 = base64.urlsafe_b64encode(own_images[0]).decode()
    denied = json.dumps(llm.calls[1], ensure_ascii=False)
    assert other_b64 not in denied
    assert "not available in this history" in denied and "do not guess" in denied
    recalled = json.dumps(llm.calls[2], ensure_ascii=False)
    assert own_b64 in recalled and other_b64 not in recalled
