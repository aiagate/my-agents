"""CUA approval policy and human-in-the-loop gate behavior."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.bus import ApprovalRequestEvent, EventBus
from my_agents.sandbox import ApprovalGate, CuaResult, CuaRunner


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


@pytest.mark.anyio
async def test_default_auto_approve_runs_stub() -> None:
    runner = CuaRunner()

    result = await runner.run("task-1", "open browser")

    assert result.output == "CUA stub (no action executed): open browser"


@pytest.mark.anyio
async def test_custom_backend_is_used() -> None:
    seen = []

    async def backend(action):
        seen.append(action)
        return CuaResult(output="custom")

    runner = CuaRunner(backend=backend, auto_approve=True)

    result = await runner.run("task-1", "click", metadata={"x": 1})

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

    runner = CuaRunner(backend=backend)

    with pytest.raises(PermissionError):
        await runner.run("task-1", "rm -rf /", metadata={"approval": "block"})
    assert called is False


@pytest.mark.anyio
async def test_allow_policy_skips_gate_when_auto_approve_false(bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    runner = CuaRunner(gate=gate, auto_approve=False)

    result = await runner.run("task-1", "click", metadata={"approval": "allow"})

    assert result.output.startswith("CUA stub")
    assert gate.pending_requests() == []


@pytest.mark.anyio
async def test_require_policy_waits_for_approval(bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    runner = CuaRunner(gate=gate, auto_approve=True)

    task = asyncio.create_task(runner.run("task-1", "click", metadata={"approval": "require"}))
    request = await _wait_for_pending(gate)

    assert request.task_id == "task-1"
    assert request.action_summary == "click"
    assert gate.resolve(request.request_id, True) is True
    assert (await task).output.startswith("CUA stub")
    assert gate.pending_requests() == []


@pytest.mark.anyio
async def test_require_policy_denied_raises(bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    runner = CuaRunner(gate=gate)

    task = asyncio.create_task(runner.run("task-1", "click", metadata={"approval": "require"}))
    request = await _wait_for_pending(gate)
    assert gate.resolve(request.request_id, False) is True

    with pytest.raises(PermissionError):
        await task
    assert gate.resolve(request.request_id, True) is False


@pytest.mark.anyio
async def test_auto_approve_false_without_policy_requires_gate(bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    runner = CuaRunner(gate=gate, auto_approve=False)

    task = asyncio.create_task(runner.run("task-1", "click"))
    request = await _wait_for_pending(gate)
    gate.resolve(request.request_id, True)

    assert (await task).output.startswith("CUA stub")


@pytest.mark.anyio
async def test_cancel_all_denies_pending_requests(bus: EventBus) -> None:
    gate = ApprovalGate(bus)
    runner = CuaRunner(gate=gate, auto_approve=False)

    task = asyncio.create_task(runner.run("task-1", "click"))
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

    gate = ApprovalGate(bus, on_request=on_request)
    runner = CuaRunner(gate=gate, auto_approve=False)

    result = await runner.run("task-1", "click")

    assert result.output.startswith("CUA stub")
    assert len(received) == 1
    assert received[0].action_summary == "click"


@pytest.mark.anyio
async def test_require_policy_without_gate_raises(bus: EventBus) -> None:
    runner = CuaRunner()

    with pytest.raises(RuntimeError):
        await runner.run("task-1", "click", metadata={"approval": "require"})
