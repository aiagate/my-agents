"""CUA approval policy and human-in-the-loop gate behavior."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from my_agents.events import ApprovalRequestEvent, EventBus
from my_agents.execution import CuaResult, CuaRunner
from my_agents.execution.approval import ApprovalGate


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()


async def _wait_for_pending(gate: ApprovalGate) -> ApprovalRequestEvent:
    for _ in range(200):
        pending = gate.pending_requests()
        if pending:
            return pending[0]
        await asyncio.sleep(0.01)
    raise AssertionError("approval request was never pending")


def _runner(gate: ApprovalGate | None = None, *, auto_approve: bool = False) -> CuaRunner:
    async def backend(action):
        return CuaResult(output="ran")

    return CuaRunner(gate, backend, auto_approve=auto_approve)


@pytest.mark.anyio
async def test_timeout_is_required_per_call_and_must_be_positive() -> None:
    runner = _runner(auto_approve=True)

    for bad in (0, -1, True, 1.5, "10"):
        invalid: Any = bad
        with pytest.raises(ValueError):
            await runner.run("task-1", "open browser", timeout_sec=invalid)

    result = await runner.run("task-1", "open browser", timeout_sec=1)
    assert result.output == "ran"


@pytest.mark.anyio
async def test_no_fixed_ceiling_on_the_call_timeout() -> None:
    seen = []

    async def backend(action):
        seen.append(action)
        return CuaResult(output="long")

    runner = CuaRunner(None, backend, auto_approve=True)

    assert (await runner.run("task-1", "click", timeout_sec=86_400 * 7)).output == "long"
    assert len(seen) == 1


@pytest.mark.anyio
async def test_confirmation_is_the_default() -> None:
    called = False

    async def backend(action):
        nonlocal called
        called = True
        return CuaResult(output="ran")

    runner = CuaRunner(None, backend)

    with pytest.raises(RuntimeError):
        await runner.run("task-1", "click", timeout_sec=5)
    assert called is False


@pytest.mark.anyio
async def test_custom_backend_is_used() -> None:
    seen = []

    async def backend(action):
        seen.append(action)
        return CuaResult(output="custom")

    runner = CuaRunner(None, backend, auto_approve=True)

    result = await runner.run("task-1", "click", metadata={"x": 1}, timeout_sec=5)

    assert result.output == "custom"
    assert seen[0].task_id == "task-1"
    assert seen[0].metadata == {"x": 1}


@pytest.mark.anyio
async def test_block_policy_raises_before_backend() -> None:
    called = False

    async def backend(action):
        nonlocal called
        called = True
        return CuaResult(output="nope")

    runner = CuaRunner(None, backend, auto_approve=True)

    with pytest.raises(PermissionError):
        await runner.run("task-1", "rm -rf /", metadata={"approval": "block"}, timeout_sec=5)
    assert called is False


@pytest.mark.anyio
async def test_metadata_allow_cannot_skip_the_gate(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    runner = _runner(gate)

    task = asyncio.create_task(runner.run("task-1", "click", metadata={"approval": "allow"}, timeout_sec=5))
    request = await _wait_for_pending(gate)

    assert request.action_summary == "click"
    gate.resolve(request.request_id, True)
    assert (await task).output == "ran"


@pytest.mark.anyio
async def test_gate_approval_runs_backend(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    runner = _runner(gate)

    task = asyncio.create_task(runner.run("task-1", "click", timeout_sec=5))
    request = await _wait_for_pending(gate)

    assert request.task_id == "task-1"
    assert gate.resolve(request.request_id, True) is True
    assert (await task).output == "ran"
    assert gate.pending_requests() == []


@pytest.mark.anyio
async def test_gate_denial_raises(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    runner = _runner(gate)

    task = asyncio.create_task(runner.run("task-1", "click", timeout_sec=5))
    request = await _wait_for_pending(gate)
    assert gate.resolve(request.request_id, False) is True

    with pytest.raises(PermissionError):
        await task
    assert gate.resolve(request.request_id, True) is False


@pytest.mark.anyio
async def test_cancel_all_denies_pending_requests(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    runner = _runner(gate)

    task = asyncio.create_task(runner.run("task-1", "click", timeout_sec=5))
    await _wait_for_pending(gate)

    gate.cancel_all()
    assert gate.pending_requests() == []
    with pytest.raises(PermissionError):
        await task


@pytest.mark.anyio
async def test_on_request_callback_receives_event(bus: EventBus) -> None:
    received = []

    async def on_request(event):
        received.append(event)
        gate.resolve(event.request_id, True)

    gate = ApprovalGate(bus.publish, on_request=on_request)
    runner = _runner(gate)

    result = await runner.run("task-1", "click", timeout_sec=5)

    assert result.output == "ran"
    assert len(received) == 1
    assert received[0].action_summary == "click"


@pytest.mark.anyio
async def test_timeout_includes_approval_and_clears_pending_request(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    task = asyncio.create_task(_runner(gate).run("task-1", "click", timeout_sec=1))
    request = await _wait_for_pending(gate)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(asyncio.shield(task), timeout=3)
    assert task.done()
    assert not gate.resolve(request.request_id, True)


@pytest.mark.anyio
async def test_call_timeout_wins_over_a_slow_backend() -> None:
    async def backend(action):
        await asyncio.sleep(30)
        return CuaResult(output="too late")

    runner = CuaRunner(None, backend, auto_approve=True)

    with pytest.raises(TimeoutError):
        await runner.run("task-1", "click", timeout_sec=1)
