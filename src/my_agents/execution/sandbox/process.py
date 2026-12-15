import asyncio
import os
import signal
from pathlib import Path
from typing import Any


def validate_timeout_sec(timeout_sec: Any) -> int:
    """Return a positive integer timeout. There is no upper limit per call."""
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
        raise ValueError("timeout_sec must be a positive integer")
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be a positive integer")
    return timeout_sec


def _validate_command(command: Any) -> str:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    return command


def _validate_non_overlapping_mounts(workspace: Path, vault: Path | None) -> None:
    if vault is None:
        return
    workspace = workspace.expanduser().resolve()
    vault = vault.expanduser().resolve()
    if workspace == vault or workspace.is_relative_to(vault) or vault.is_relative_to(workspace):
        raise ValueError("workspace_path and obsidian_vault_path must not overlap")


def _resolve_timeout(timeout_sec: int | None, default_timeout_sec: int) -> int:
    return validate_timeout_sec(default_timeout_sec if timeout_sec is None else timeout_sec)


def _decode(data: bytes | None) -> str:
    return data.decode("utf-8", errors="replace") if data else ""


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


async def _start_streams(
    proc: asyncio.subprocess.Process,
) -> tuple[asyncio.Task[bytes], asyncio.Task[bytes]]:
    assert proc.stdout is not None and proc.stderr is not None
    return (
        asyncio.create_task(proc.stdout.read()),
        asyncio.create_task(proc.stderr.read()),
    )


async def _gather_output_tasks(
    stdout_task: asyncio.Task[bytes], stderr_task: asyncio.Task[bytes], timeout: float = 5.0
) -> tuple[bytes, bytes]:
    try:
        return await asyncio.wait_for(asyncio.gather(stdout_task, stderr_task), timeout=timeout)
    except TimeoutError:
        await _discard_streams(stdout_task, stderr_task)
        return b"", b""


async def _discard_streams(*tasks: asyncio.Task[bytes]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _reap(proc: asyncio.subprocess.Process) -> None:
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except TimeoutError:
        try:
            proc.kill()
        except OSError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except (TimeoutError, OSError):
            pass
    except OSError:
        pass


async def _read_stream_bounded(stream: asyncio.StreamReader, max_bytes: int) -> bytes:
    """Drain a pipe to EOF, keeping only the first max_bytes."""
    head = bytearray()
    while chunk := await stream.read(65536):
        if len(head) < max_bytes:
            head.extend(chunk[: max_bytes - len(head)])
    return bytes(head)
