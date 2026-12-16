import asyncio
import logging
import shutil
import tempfile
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
    _resolve_timeout,
    _start_streams,
    _validate_command,
    _validate_non_overlapping_mounts,
)
from .staging import _commit_staged, _read_staged_file, _stage_regular_files

_DEFAULT_IMAGE = "python:3.13-slim"
_VAULT_MOUNTS: tuple[tuple[str, str, str], ...] = (
    ("00_inbox", "/vault/00_inbox", "rw"),
    ("01_handoffs", "/vault/01_handoffs", "rw"),
    ("10_memory", "/vault/10_memory", "ro"),
    ("MEMORY.md", "/vault/MEMORY.md", "ro"),
    ("TOOLS.md", "/vault/TOOLS.md", "ro"),
    ("USER.md", "/vault/USER.md", "rw"),
)


def _is_mountable_dir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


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
        default_timeout_sec: int = 120,
    ) -> None:
        self.workspace_path = workspace_path
        self.vault_path = vault_path
        self.docker_image = docker_image
        self.default_timeout_sec = default_timeout_sec

    @property
    def agent_workspace_path(self) -> Path:
        return Path("/workspace")

    @property
    def agent_vault_path(self) -> Path | None:
        return Path("/vault") if self.vault_path is not None else None

    def _mount_specs(
        self, inbox_mount_path: Path | None, handoffs_mount_path: Path | None, user_mount_path: Path | None
    ) -> list[str]:
        """One runtime-agnostic source:target:mode list for `-v`."""
        specs = [f"{self.workspace_path.expanduser().resolve()}:/workspace:rw"]
        vault = self.vault_path
        if vault is None or not vault.exists():
            return specs
        vault = vault.expanduser().resolve()
        for name, target, mode in _VAULT_MOUNTS:
            if name == "00_inbox":
                source = inbox_mount_path if inbox_mount_path is not None else None
            elif name == "01_handoffs":
                source = handoffs_mount_path if handoffs_mount_path is not None else None
            elif name == "USER.md":
                source = user_mount_path
            else:
                source = vault / name
            if source is None:
                continue
            if name.endswith(".md"):
                if not source.is_file(follow_symlinks=False):
                    continue
            elif not _is_mountable_dir(source):
                continue
            specs.append(f"{source}:{target}:{mode}")
        return specs

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
        user_mount_path: Path | None,
    ) -> list[str]:
        raise NotImplementedError

    async def execute(self, command: str, timeout_sec: int | None = None) -> BashResult:
        _validate_non_overlapping_mounts(self.workspace_path, self.vault_path)
        command = _validate_command(command)
        timeout = _resolve_timeout(timeout_sec, self.default_timeout_sec)
        if shutil.which(self._binary) is None:
            raise RuntimeError(self._unavailable_message)
        self.workspace_path.mkdir(parents=True, exist_ok=True)

        container_name = f"my-agents-bash-{uuid.uuid4().hex[:12]}"
        inbox: Path | None = None
        inbox_staging: Path | None = None
        inbox_originals: dict[str, bytes] = {}
        handoffs: Path | None = None
        handoffs_staging: Path | None = None
        handoffs_originals: dict[str, bytes] = {}
        user_note_path: Path | None = None
        staged_user_note: Path | None = None
        original_user_bytes: bytes | None = None
        try:
            with timing.measure("sandbox_prepare", tool="execute_bash"):
                if self.vault_path is not None:
                    inbox = self.vault_path / "00_inbox"
                    if _is_mountable_dir(inbox):
                        try:
                            inbox_staging, inbox_originals = _stage_regular_files(inbox, "my-agents-inbox-")
                        except OSError as exc:
                            raise RuntimeError("failed to stage inbox") from exc
                    handoffs = self.vault_path / "01_handoffs"
                    if _is_mountable_dir(handoffs):
                        try:
                            handoffs_staging, handoffs_originals = _stage_regular_files(handoffs, "my-agents-handoffs-")
                        except OSError as exc:
                            raise RuntimeError("failed to stage handoffs") from exc
                    # Apple Container shares permissions for file mounts from the same host directory.
                    user_note_path = self.vault_path / "USER.md"
                    original_user_bytes = _read_staged_file(str(user_note_path))
                    if original_user_bytes is not None:
                        staged_user_note = Path(tempfile.mkdtemp(prefix="my-agents-user-")) / "USER.md"
                        staged_user_note.write_bytes(original_user_bytes)
                argv = self._build_exec_argv(
                    command,
                    container_name,
                    inbox_mount_path=inbox_staging,
                    handoffs_mount_path=handoffs_staging,
                    user_mount_path=staged_user_note,
                )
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
                    commit_report = _commit_staged(
                        inbox_staging,
                        inbox,
                        inbox_originals,
                        handoffs_staging,
                        handoffs,
                        handoffs_originals,
                        staged_user_note,
                        user_note_path,
                        original_user_bytes,
                    )
                return BashResult(
                    stdout=_decode(stdout),
                    stderr=_decode(stderr) + commit_report,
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
                commit_report = _commit_staged(
                    inbox_staging,
                    inbox,
                    inbox_originals,
                    handoffs_staging,
                    handoffs,
                    handoffs_originals,
                    staged_user_note,
                    user_note_path,
                    original_user_bytes,
                )
            return BashResult(
                stdout=_decode(stdout),
                stderr=_decode(stderr) + commit_report,
                exit_code=proc.returncode if proc.returncode is not None else -1,
                timed_out=False,
                duration_ms=round((monotonic() - started) * 1000),
            )
        finally:
            with timing.measure("sandbox_host_cleanup", tool="execute_bash"):
                if staged_user_note is not None:
                    shutil.rmtree(staged_user_note.parent, ignore_errors=True)
                if inbox_staging is not None:
                    shutil.rmtree(inbox_staging, ignore_errors=True)
                if handoffs_staging is not None:
                    shutil.rmtree(handoffs_staging, ignore_errors=True)

    async def _kill_container(self, container_name: str) -> None:
        await _stop_container(self._binary, container_name, delete=self._delete_on_stop)


class DockerGVisorSandbox(_ContainerSandbox):
    _binary = "docker"
    _unavailable_message = "docker binary is not available for gVisor execution"

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
        user_mount_path: Path | None,
    ) -> list[str]:
        return self.build_docker_command(
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            user_mount_path=user_mount_path,
        )

    def build_docker_command(
        self,
        command: str,
        container_name: str,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        user_mount_path: Path | None = None,
    ) -> list[str]:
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
        for spec in self._mount_specs(inbox_mount_path, handoffs_mount_path, user_mount_path):
            argv.extend(["-v", spec])
        argv.extend([self.docker_image, "bash", "-lc", command])
        return argv


class AppleContainerSandbox(_ContainerSandbox):
    """Apple Container CLI: one Virtualization.framework microVM per run."""

    _binary = "container"
    _unavailable_message = "container binary is not available for Apple Container execution"
    _delete_on_stop = True

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
        user_mount_path: Path | None,
    ) -> list[str]:
        return self.build_container_command(
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            user_mount_path=user_mount_path,
        )

    def build_container_command(
        self,
        command: str,
        container_name: str,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        user_mount_path: Path | None = None,
    ) -> list[str]:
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
        for spec in self._mount_specs(inbox_mount_path, handoffs_mount_path, user_mount_path):
            argv.extend(["-v", spec])
        argv.extend([self.docker_image, "bash", "-lc", command])
        return argv
