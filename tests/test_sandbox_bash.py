"""Tests for the host bash sandbox."""

import asyncio
import os
from pathlib import Path

import pytest

from my_agents.config import Settings
from my_agents.sandbox import BashSandbox, create_bash_sandbox


@pytest.fixture
def sandbox(tmp_workspace: Path) -> BashSandbox:
    return BashSandbox(tmp_workspace, default_timeout_sec=5)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.anyio
async def test_runs_on_host_in_workspace(sandbox: BashSandbox, tmp_workspace: Path) -> None:
    result = await sandbox.execute("printf hi; pwd")

    assert result.stdout == f"hi{tmp_workspace}\n"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.duration_ms >= 0


@pytest.mark.anyio
async def test_reports_stderr_and_exit_code(sandbox: BashSandbox) -> None:
    result = await sandbox.execute("echo out; echo err >&2; exit 3")

    assert result.stdout == "out\n"
    assert result.stderr == "err\n"
    assert result.exit_code == 3
    assert result.timed_out is False


@pytest.mark.anyio
async def test_creates_missing_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "nested" / "workspace"
    sandbox = BashSandbox(workspace)

    result = await sandbox.execute("pwd")

    assert workspace.is_dir()
    assert result.stdout.strip() == str(workspace)


@pytest.mark.anyio
async def test_create_bash_sandbox_uses_settings_path(tmp_workspace: Path) -> None:
    sandbox = create_bash_sandbox(Settings(workspace_path=tmp_workspace))

    assert sandbox.workspace_path == tmp_workspace


@pytest.mark.anyio
@pytest.mark.parametrize("command", ["", "   \n"])
async def test_rejects_empty_command(sandbox: BashSandbox, command: str) -> None:
    with pytest.raises(ValueError):
        await sandbox.execute(command)


@pytest.mark.anyio
@pytest.mark.parametrize("timeout_sec", [0, -1])
async def test_rejects_non_positive_timeout(sandbox: BashSandbox, timeout_sec: int) -> None:
    with pytest.raises(ValueError):
        await sandbox.execute("true", timeout_sec=timeout_sec)


@pytest.mark.anyio
async def test_timeout_kills_child_processes(sandbox: BashSandbox, tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    command = f"sleep 30 & echo $! > {pid_file}; wait"

    result = await sandbox.execute(command, timeout_sec=1)

    assert result.timed_out is True
    child_pid = int(pid_file.read_text().strip())
    for _ in range(50):
        if not _pid_alive(child_pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(child_pid)


@pytest.mark.anyio
async def test_cancellation_raises_and_kills_process_group(sandbox: BashSandbox, tmp_path: Path) -> None:
    pid_file = tmp_path / "cancel.pid"
    task = asyncio.create_task(sandbox.execute(f"sleep 30 & echo $! > {pid_file}; wait"))

    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.02)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    child_pid = int(pid_file.read_text().strip())
    for _ in range(50):
        if not _pid_alive(child_pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(child_pid)
