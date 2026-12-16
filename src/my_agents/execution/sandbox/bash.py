import asyncio
from pathlib import Path
from time import monotonic

from my_agents.config import Settings
from my_agents.execution.models import BashResult

from .container import AppleContainerSandbox, DockerGVisorSandbox
from .process import (
    _decode,
    _kill_process_group,
    _validate_command,
    _validate_non_overlapping_mounts,
    validate_timeout_sec,
)


class BashSandbox:
    """Run commands on the host. Local dev only: the workspace is not a boundary."""

    def __init__(self, workspace_path: Path, *, vault_path: Path | None = None) -> None:
        self.workspace_path = workspace_path
        self.vault_path = vault_path

    @property
    def agent_workspace_path(self) -> Path:
        return self.workspace_path.expanduser().resolve()

    @property
    def agent_vault_path(self) -> Path | None:
        return self.vault_path.expanduser().resolve() if self.vault_path is not None else None

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        _validate_non_overlapping_mounts(self.workspace_path, self.vault_path)
        command = _validate_command(command)
        timeout = validate_timeout_sec(timeout_sec)
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        start = monotonic()
        spawn = asyncio.create_task(
            asyncio.create_subprocess_shell(
                command,
                cwd=self.workspace_path,
                executable="/bin/bash",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        )
        try:
            proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            proc = await spawn
            _kill_process_group(proc)
            await proc.communicate()
            raise

        output = asyncio.create_task(proc.communicate())
        timed_out = False
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(output), timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            _kill_process_group(proc)
            stdout, stderr = await output
            if isinstance(exc, asyncio.CancelledError):
                raise
            timed_out = True
        assert proc.returncode is not None
        return BashResult(
            stdout=_decode(stdout),
            stderr=_decode(stderr),
            exit_code=-1 if timed_out else proc.returncode,
            timed_out=timed_out,
            duration_ms=round((monotonic() - start) * 1000),
        )


def create_bash_sandbox(settings: Settings) -> BashSandbox | DockerGVisorSandbox | AppleContainerSandbox:
    """Pick the adapter from settings. ``gvisor`` is the default isolation mode."""
    workspace = settings.workspace_path
    vault = settings.obsidian_vault_path
    image = settings.docker_image
    mode = settings.sandbox_mode
    if mode == "local_dev":
        return BashSandbox(workspace, vault_path=vault)
    if mode == "apple_container":
        return AppleContainerSandbox(workspace, vault_path=vault, docker_image=image)
    if mode == "gvisor":
        return DockerGVisorSandbox(workspace, vault_path=vault, docker_image=image)
    raise ValueError(f"unknown sandbox_mode: {mode}")
