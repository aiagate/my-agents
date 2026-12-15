from pathlib import Path

import pytest

from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.events import EventBus


@pytest.mark.anyio
async def test_orphaned_running_job_is_recorded_as_failed_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "store.db"
    store = SQLiteJobStore(db_path)
    await store.start()
    await store.create_job("job-1", "bash", {"prompt": "slow"})
    await store.update_job("job-1", status="running")
    await store.close()

    restored = SQLiteJobStore(db_path)
    await restored.start()
    try:
        orphaned = await restored.get_job("job-1")
        assert orphaned.status == "failed"
        assert orphaned.result_summary.startswith("interrupted:")
        assert await restored.list_jobs("running") == []

        # Never re-run: a further restart keeps the recorded failure.
        await restored.start()
        assert (await restored.get_job("job-1")).status == "failed"
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_restart_keeps_jobs_this_store_is_running(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "store.db")
    await store.start()
    try:
        await store.create_job("live", "bash")
        await store.update_job("live", status="running")
        await store.create_job("live-at-create", "bash", status="running")

        await store.start()  # same instance: these jobs are genuinely in flight

        assert (await store.get_job("live")).status == "running"
        assert (await store.get_job("live-at-create")).status == "running"

        await store.update_job("live", status="completed", result_summary="done")
        await store.start()
        assert (await store.get_job("live")).status == "completed"
    finally:
        await store.close()


@pytest.mark.anyio
async def test_job_lifecycle(store: SQLiteJobStore) -> None:
    created = await store.create_job("job-1", "bash", {"command": "ls"})
    assert (created.status, created.payload) == ("queued", {"command": "ls"})
    assert await store.get_job("job-1") == created

    running = await store.update_job("job-1", status="running", result_summary="working")
    assert (running.status, running.result_summary) == ("running", "working")

    completed = await store.update_job(
        "job-1", status="completed", result_summary="done", inbox_path="00_inbox/job-1.md"
    )
    assert (completed.status, completed.inbox_path) == ("completed", "00_inbox/job-1.md")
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
