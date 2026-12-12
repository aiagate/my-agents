import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path
from time import monotonic

from my_agents.config import Settings

from .models import BashResult


class BashSandbox:
    """Run trusted commands on the host; the workspace is not an isolation boundary."""

    def __init__(self, workspace_path: Path, default_timeout_sec: int = 120) -> None:
        self.workspace_path = workspace_path
        self.default_timeout_sec = default_timeout_sec

    async def execute(
        self, command: str, timeout_sec: int | None = None, cwd: Path | None = None
    ) -> BashResult:
        if not command.strip():
            raise ValueError("empty command")
        timeout = self.default_timeout_sec if timeout_sec is None else timeout_sec
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        start = monotonic()
        spawn = asyncio.create_task(asyncio.create_subprocess_shell(
            command, cwd=cwd or self.workspace_path, executable="/bin/bash",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        ))
        try:
            proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            proc = await spawn
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.communicate()
            raise

        output = asyncio.create_task(proc.communicate())
        timed_out = False
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(output), timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = await output
            if isinstance(exc, asyncio.CancelledError):
                raise
            timed_out = True
        assert proc.returncode is not None
        return BashResult(stdout.decode(errors="replace"), stderr.decode(errors="replace"),
                          proc.returncode, timed_out, round((monotonic() - start) * 1000))


def create_bash_sandbox(settings: Settings) -> BashSandbox:
    return BashSandbox(settings.workspace_path)
