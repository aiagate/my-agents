from pathlib import Path

import pytest

from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.events import EventBus


@pytest.mark.anyio
async def test_job_lifecycle(store: SQLiteJobStore) -> None:
    created = await store.create_job("job-1", "general", {"command": "ls"})
    assert (created.status, created.payload) == ("queued", {"command": "ls"})
    assert await store.get_job("job-1") == created

    running = await store.update_job("job-1", status="running", result_summary="working")
    assert (running.status, running.result_summary) == ("running", "working")

    completed = await store.update_job("job-1", status="completed", result_summary="done")
    assert (completed.status, completed.result_summary) == ("completed", "done")
    assert await store.list_jobs() == [completed]
    assert await store.list_jobs("completed") == [completed]
    assert await store.list_jobs("failed") == []

    with pytest.raises(KeyError):
        await store.get_job("missing")
    with pytest.raises(KeyError):
        await store.update_job("missing", status="failed")


@pytest.mark.anyio
async def test_event_restart_does_not_fail_a_running_worker(store: SQLiteJobStore, tmp_path: Path) -> None:
    await store.create_job("live", "general", status="running")
    bus = EventBus(tmp_path / "bus.db")
    try:
        await bus.start()
    finally:
        await bus.close()
    assert (await store.get_job("live")).status == "running"
