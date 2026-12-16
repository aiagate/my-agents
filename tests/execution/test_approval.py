"""Approval gate request lifecycle."""

import asyncio

import pytest

from my_agents.execution.approval import ApprovalAction, ApprovalGate, ApprovalRequest


async def _wait_for_pending(gate: ApprovalGate) -> ApprovalRequest:
    for _ in range(200):
        pending = gate.pending_requests()
        if pending:
            return pending[0]
        await asyncio.sleep(0.01)
    raise AssertionError("approval request was never pending")


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_gate_tracks_and_resolves_request(approved: bool) -> None:
    gate = ApprovalGate()
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "send report", "external effect")))
    request = await _wait_for_pending(gate)

    assert (request.task_id, request.action_summary, request.reason) == ("task-1", "send report", "external effect")
    assert gate.resolve(request.request_id, approved) is True
    assert await task is approved
    assert gate.pending_requests() == []
    assert gate.resolve(request.request_id, not approved) is False


@pytest.mark.anyio
async def test_cancel_all_denies_pending_requests() -> None:
    gate = ApprovalGate()
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "click")))
    await _wait_for_pending(gate)

    gate.cancel_all()
    assert gate.pending_requests() == []
    assert await task is False


@pytest.mark.anyio
async def test_on_request_callback_receives_request() -> None:
    received = []

    async def on_request(request: ApprovalRequest) -> None:
        received.append(request)
        gate.resolve(request.request_id, True)

    gate = ApprovalGate(on_request=on_request)
    assert await gate.request(ApprovalAction("task-1", "click")) is True

    assert len(received) == 1
    assert received[0].action_summary == "click"


@pytest.mark.anyio
async def test_cancelled_request_clears_pending() -> None:
    gate = ApprovalGate()
    task = asyncio.create_task(gate.request(ApprovalAction("task-1", "click")))
    request = await _wait_for_pending(gate)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.pending_requests() == []
    assert gate.resolve(request.request_id, True) is False
