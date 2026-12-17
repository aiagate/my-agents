import asyncio
import logging
import shutil
import uuid
from contextlib import suppress
from pathlib import Path
from time import monotonic

from my_agents import timing
from my_agents.execution.models import BashResult

from .process import (
    _decode,
    _discard_streams,
    _gather_output_tasks,
    _read_stream_bounded,
    _reap,
    _start_streams,
    _validate_command,
    _validate_non_overlapping_mounts,
    validate_timeout_sec,
)

_DEFAULT_IMAGE = "python:3.13-slim"


async def _run_cleanup_cmd(argv: list[str], timeout: float = 5.0) -> tuple[int | None, str]:
    """Run a teardown command, returning its exit code and stderr."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        return None, str(exc)
    assert proc.stderr is not None
    stderr_task = asyncio.create_task(_read_stream_bounded(proc.stderr, 4096))
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
    except TimeoutError:
        try:
            proc.kill()
        except OSError:
            pass
        with suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        await _discard_streams(stderr_task)
        return None, "cleanup timed out"
    except OSError as exc:
        await _discard_streams(stderr_task)
        return None, str(exc)
    try:
        stderr_bytes = await asyncio.wait_for(stderr_task, timeout=2.0)
    except TimeoutError:
        await _discard_streams(stderr_task)
        return proc.returncode, ""
    return proc.returncode, _decode(stderr_bytes).strip()


_ABSENT_CONTAINER_MARKERS = (
    "notfound",
    "not found",
    "no such container",
    "does not exist",
)


def _is_container_absent(stderr: str, container_name: str, *, allow_not_running: bool = False) -> bool:
    lowered = stderr.lower()
    target = container_name.lower()
    if not target or target not in lowered:
        return False
    if any(marker in lowered for marker in _ABSENT_CONTAINER_MARKERS):
        return True
    return allow_not_running and f"container {target} is not running" in lowered


async def _stop_container(binary: str, container_name: str, *, delete: bool = False) -> None:
    kill_rc, kill_err = await _run_cleanup_cmd([binary, "kill", container_name])
    if not delete:
        if kill_rc == 0 or _is_container_absent(kill_err, container_name, allow_not_running=True):
            return
        raise RuntimeError(f"failed to stop {binary} container {container_name}: {kill_err}")
    delete_rc, delete_err = await _run_cleanup_cmd([binary, "delete", "--force", container_name])
    if delete_rc == 0 or _is_container_absent(delete_err, container_name):
        return
    raise RuntimeError(f"failed to clean up {binary} container {container_name}: {delete_err or kill_err}")


class _ContainerSandbox:
    _binary = ""
    _unavailable_message = ""
    _delete_on_stop = False

    def __init__(
        self,
        workspace_path: Path,
        *,
        vault_path: Path | None = None,
        docker_image: str = _DEFAULT_IMAGE,
    ) -> None:
        self.workspace_path = workspace_path
        self.vault_path = vault_path
        self.docker_image = docker_image

    @property
    def agent_workspace_path(self) -> Path:
        return Path("/workspace")

    @property
    def agent_vault_path(self) -> Path | None:
        return Path("/vault") if self._resolve_vault_dir() is not None else None

    def _resolve_vault_dir(self) -> Path | None:
        if self.vault_path is None:
            return None
        try:
            expanded = self.vault_path.expanduser()
            if expanded.is_symlink() or not expanded.is_dir():
                return None
            return expanded.resolve()
        except OSError:
            return None

    def _mount_specs(self) -> list[str]:
        """One runtime-agnostic source:target:mode list for `-v`."""
        specs = [f"{self.workspace_path.expanduser().resolve()}:/workspace:rw"]
        vault = self._resolve_vault_dir()
        if vault is None:
            return specs
        specs.append(f"{vault}:/vault:rw")
        return specs

    def _build_exec_argv(self, command: str, container_name: str) -> list[str]:
        raise NotImplementedError

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        _validate_non_overlapping_mounts(self.workspace_path, self.vault_path)
        command = _validate_command(command)
        timeout = validate_timeout_sec(timeout_sec)
        if shutil.which(self._binary) is None:
            raise RuntimeError(self._unavailable_message)
        self.workspace_path.mkdir(parents=True, exist_ok=True)

        container_name = f"my-agents-bash-{uuid.uuid4().hex[:12]}"
        argv = self._build_exec_argv(command, container_name)
        started = monotonic()
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        )
        try:
            # Host CLI process creation only; this is not VM startup.
            with timing.measure("sandbox_host_cli_spawn", tool="execute_bash"):
                proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            with timing.measure("sandbox_cleanup", tool="execute_bash"):
                with suppress(OSError):
                    spawned = await spawn
                    spawned.kill()
                    await _reap(spawned)
                with suppress(RuntimeError):
                    await self._kill_container(container_name)
            raise
        except OSError as exc:
            raise RuntimeError(f"failed to start {self._binary} container") from exc

        stdout_task, stderr_task = await _start_streams(proc)
        try:
            # container run includes VM start, command execution and --rm teardown together.
            with timing.measure("sandbox_container_run_combined", tool="execute_bash"):
                await asyncio.wait_for(proc.wait(), timeout=timeout)
        except TimeoutError:
            cleanup_error: RuntimeError | None = None
            with timing.measure("sandbox_cleanup", tool="execute_bash"):
                try:
                    await self._kill_container(container_name)
                except RuntimeError as exc:
                    cleanup_error = exc
                await _reap(proc)
            if cleanup_error is not None:
                await _discard_streams(stdout_task, stderr_task)
                raise cleanup_error from None
            with timing.measure("sandbox_finalize", tool="execute_bash"):
                stdout, stderr = await _gather_output_tasks(stdout_task, stderr_task)
            return BashResult(
                stdout=_decode(stdout),
                stderr=_decode(stderr),
                exit_code=-1,
                timed_out=True,
                duration_ms=round((monotonic() - started) * 1000),
            )
        except asyncio.CancelledError:
            with timing.measure("sandbox_cleanup", tool="execute_bash"):
                try:
                    await self._kill_container(container_name)
                except RuntimeError as exc:
                    logging.getLogger(__name__).warning(
                        "%s cleanup failed for %s: %s", self._binary, container_name, exc
                    )
                await _reap(proc)
                await _discard_streams(stdout_task, stderr_task)
            raise
        except OSError as exc:
            cleanup_error = None
            with timing.measure("sandbox_cleanup", tool="execute_bash"):
                try:
                    await self._kill_container(container_name)
                except RuntimeError as cleanup_exc:
                    cleanup_error = cleanup_exc
                await _reap(proc)
                await _discard_streams(stdout_task, stderr_task)
            detail = str(exc)
            if cleanup_error is not None:
                detail += f"; cleanup: {cleanup_error}"
            raise RuntimeError(f"{self._binary} execution failed: {detail}") from exc

        with timing.measure("sandbox_finalize", tool="execute_bash"):
            stdout, stderr = await _gather_output_tasks(stdout_task, stderr_task)
        return BashResult(
            stdout=_decode(stdout),
            stderr=_decode(stderr),
            exit_code=proc.returncode if proc.returncode is not None else -1,
            timed_out=False,
            duration_ms=round((monotonic() - started) * 1000),
        )

    async def _kill_container(self, container_name: str) -> None:
        await _stop_container(self._binary, container_name, delete=self._delete_on_stop)


class DockerGVisorSandbox(_ContainerSandbox):
    _binary = "docker"
    _unavailable_message = "docker binary is not available for gVisor execution"

    def _build_exec_argv(self, command: str, container_name: str) -> list[str]:
        # No --network flag: Docker defaults to outbound-capable networking.
        argv = [
            "docker",
            "run",
            "--rm",
            "--runtime=runsc",
            "--name",
            container_name,
            "--workdir",
            "/workspace",
        ]
        for spec in self._mount_specs():
            argv.extend(["-v", spec])
        argv.extend([self.docker_image, "bash", "-lc", command])
        return argv


class AppleContainerSandbox(_ContainerSandbox):
    """Apple Container CLI: one Virtualization.framework microVM per run."""

    _binary = "container"
    _unavailable_message = "container binary is not available for Apple Container execution"
    _delete_on_stop = True

    def _build_exec_argv(self, command: str, container_name: str) -> list[str]:
        # No --network flag: Apple Container attaches networking by default.
        argv = [
            "container",
            "run",
            "--rm",
            "--progress",
            "none",
            "--name",
            container_name,
            "--workdir",
            "/workspace",
        ]
        for spec in self._mount_specs():
            argv.extend(["-v", spec])
        argv.extend([self.docker_image, "bash", "-lc", command])
        return argv
