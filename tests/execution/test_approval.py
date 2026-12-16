"""Approval gate request lifecycle."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from my_agents.events import ApprovalRequestEvent, EventBus
from my_agents.execution.approval import ApprovalAction, ApprovalGate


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
@pytest.mark.parametrize("approved", [True, False])
async def test_gate_publishes_and_resolves_request(bus: EventBus, approved: bool) -> None:
    gate = ApprovalGate(bus.publish)
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "send report", "external effect")))
    request = await _wait_for_pending(gate)

    assert (request.task_id, request.action_summary, request.reason) == ("task-1", "send report", "external effect")
    assert gate.resolve(request.request_id, approved) is True
    assert await task is approved
    assert gate.pending_requests() == []
    assert gate.resolve(request.request_id, not approved) is False


@pytest.mark.anyio
async def test_cancel_all_denies_pending_requests(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "click")))
    await _wait_for_pending(gate)

    gate.cancel_all()
    assert gate.pending_requests() == []
    assert await task is False


@pytest.mark.anyio
async def test_on_request_callback_receives_event(bus: EventBus) -> None:
    received = []

    async def on_request(event):
        received.append(event)
        gate.resolve(event.request_id, True)

    gate = ApprovalGate(bus.publish, on_request=on_request)
    assert await gate.request(ApprovalAction("task-1", "click")) is True

    assert len(received) == 1
    assert received[0].action_summary == "click"


@pytest.mark.anyio
async def test_cancelled_request_clears_pending(bus: EventBus) -> None:
    gate = ApprovalGate(bus.publish)
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "click")))
    request = await _wait_for_pending(gate)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.pending_requests() == []
    assert gate.resolve(request.request_id, True) is False
