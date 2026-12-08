"""Bash adapters: gVisor-isolated Docker containers or local dev subprocesses."""

import asyncio
import logging
import os
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from my_agents.config import Settings
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox.models import BashOutput, SandboxMounts

_DISPATCH_SCRIPT = Path(__file__).resolve().parents[1] / "sessions" / "dispatch.py"
_DISPATCH_CONTAINER_PATH = "/opt/my-agents/dispatch.py"
_VAULT_MOUNTS: tuple[tuple[str, str, str], ...] = (
    ("00_inbox", "/vault/00_inbox", "rw"),
    ("01_handoffs", "/vault/01_handoffs", "rw"),
    ("10_memory", "/vault/10_memory", "ro"),
    ("MEMORY.md", "/vault/MEMORY.md", "ro"),
)
_MAX_HANDOFF_LINES = 40


class BashSandbox(Protocol):
    @property
    def agent_workspace_path(self) -> Path: ...

    @property
    def agent_vault_path(self) -> Path | None: ...

    @property
    def dispatch_command(self) -> str: ...

    async def execute(
        self, command: str, timeout_sec: int
    ) -> Result[BashOutput, AppError]: ...


def validate_timeout_sec(
    timeout_sec: Any, max_timeout_sec: int
) -> Result[int, AppError]:
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
        return Err(AppError("invalid_timeout", "timeout_sec must be an integer"))
    if timeout_sec <= 0 or timeout_sec > max_timeout_sec:
        return Err(
            AppError(
                "invalid_timeout",
                f"timeout_sec must be between 1 and {max_timeout_sec}",
            )
        )
    return Ok(timeout_sec)


def _validate_command(command: Any) -> Result[str, AppError]:
    if not isinstance(command, str) or not command.strip():
        return Err(AppError("invalid_command", "command must be a non-empty string"))
    return Ok(command)


def _validate_non_overlapping_mounts(
    mounts: SandboxMounts,
) -> Result[None, AppError]:
    if mounts.vault_path is None:
        return Ok(None)
    workspace = mounts.workspace.resolve()
    vault = mounts.vault_path.resolve()
    if (
        workspace == vault
        or workspace.is_relative_to(vault)
        or vault.is_relative_to(workspace)
    ):
        return Err(
            AppError(
                "invalid_mounts",
                "workspace and obsidian_vault_path must not overlap",
            )
        )
    return Ok(None)


def _is_mountable_dir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _decode(data: bytes | None) -> str:
    return data.decode("utf-8", errors="replace") if data else ""


async def _read_stream_bounded(stream: asyncio.StreamReader, max_bytes: int) -> bytes:
    """Drain a pipe to EOF, keeping only the first max_bytes."""
    head = bytearray()
    dropped = 0
    while chunk := await stream.read(65536):
        if len(head) < max_bytes:
            take = min(max_bytes - len(head), len(chunk))
            head.extend(chunk[:take])
            dropped += len(chunk) - take
        else:
            dropped += len(chunk)
    if dropped:
        head.extend(f"\n...[truncated {dropped} bytes]".encode())
    return bytes(head)


async def _discard_streams(*tasks: asyncio.Task[bytes]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _gather_output(
    stdout_task: asyncio.Task[bytes],
    stderr_task: asyncio.Task[bytes],
    timeout: float = 5.0,
) -> tuple[bytes, bytes]:
    try:
        return await asyncio.wait_for(
            asyncio.gather(stdout_task, stderr_task), timeout=timeout
        )
    except TimeoutError:
        await _discard_streams(stdout_task, stderr_task)
        return b"", b""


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


async def _run_cleanup_cmd(
    argv: list[str], timeout: float = 5.0
) -> tuple[int | None, str]:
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
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except (TimeoutError, OSError):
            pass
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


def _is_container_absent(
    stderr: str, container_name: str, *, allow_not_running: bool = False
) -> bool:
    lowered = stderr.lower()
    target = container_name.lower()
    if not target or target not in lowered:
        return False
    if any(marker in lowered for marker in _ABSENT_CONTAINER_MARKERS):
        return True
    return allow_not_running and f"container {target} is not running" in lowered


async def _stop_container(
    binary: str, container_name: str, *, delete: bool = False
) -> Result[None, AppError]:
    kill_rc, kill_err = await _run_cleanup_cmd([binary, "kill", container_name])
    if not delete:
        if kill_rc == 0 or _is_container_absent(
            kill_err, container_name, allow_not_running=True
        ):
            return Ok(None)
        return Err(
            AppError(
                "sandbox_cleanup_failed",
                f"failed to stop {binary} container {container_name}",
                kill_err,
            )
        )
    delete_rc, delete_err = await _run_cleanup_cmd(
        [binary, "delete", "--force", container_name]
    )
    if delete_rc == 0 or _is_container_absent(delete_err, container_name):
        return Ok(None)
    return Err(
        AppError(
            "sandbox_cleanup_failed",
            f"failed to clean up {binary} container {container_name}",
            delete_err or kill_err,
        )
    )


def _read_fd(fd: int) -> bytes:
    chunks: list[bytes] = []
    while chunk := os.read(fd, 65536):
        chunks.append(chunk)
    return b"".join(chunks)


def _stage_regular_files(source: Path, prefix: str) -> tuple[Path, dict[str, bytes]]:
    """Copy regular files into a per-run staging dir for rw mounting."""
    staging = Path(tempfile.mkdtemp(prefix=prefix))
    originals: dict[str, bytes] = {}
    try:
        with os.scandir(source) as entries:
            for entry in entries:
                if not entry.is_file(follow_symlinks=False):
                    continue
                data = Path(entry.path).read_bytes()
                (staging / entry.name).write_bytes(data)
                originals[entry.name] = data
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging, originals


def _stage_inbox(inbox: Path) -> tuple[Path, dict[str, bytes]]:
    return _stage_regular_files(inbox, "my-agents-inbox-")


def _stage_handoffs(handoffs: Path) -> tuple[Path, dict[str, bytes]]:
    return _stage_regular_files(handoffs, "my-agents-handoffs-")


def _read_staged_file(path: str) -> bytes | None:
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        flags = (
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        return _read_fd(fd)
    except OSError:
        return None
    finally:
        os.close(fd)


def _commit_new_inbox_files(
    staging: Path, inbox: Path, originals: dict[str, bytes]
) -> str:
    """Import new regular files; never overwrite or report untouched existing ones."""
    imported = 0
    skipped = 0
    with os.scandir(staging) as entries:
        for entry in entries:
            data = _read_staged_file(entry.path)
            if data is None:
                skipped += 1
                continue
            if entry.name in originals:
                if originals[entry.name] != data:
                    skipped += 1
                continue
            try:
                flags = (
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                )
                out_fd = os.open(inbox / entry.name, flags, 0o644)
            except OSError:
                skipped += 1
                continue
            try:
                with os.fdopen(out_fd, "wb") as handle:
                    handle.write(data)
            except OSError:
                skipped += 1
                continue
            imported += 1
    if imported == 0 and skipped == 0:
        return ""
    return f"\ninbox: imported {imported}, skipped {skipped}"


def _commit_inbox_summary(
    staging: Path | None, inbox: Path | None, originals: dict[str, bytes]
) -> str:
    if staging is None or inbox is None:
        return ""
    return _commit_new_inbox_files(staging, inbox, originals)


def _atomic_write_bytes(path: Path, data: bytes) -> bool:
    if path.is_symlink():
        return False
    try:
        fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        return False
    return True


def _commit_handoffs(staging: Path, handoffs: Path, originals: dict[str, bytes]) -> str:
    """Copy new or changed staged handoffs back, only when 40 lines or fewer."""
    if handoffs.is_symlink() or not handoffs.is_dir():
        return "\nhandoffs: skipped (unsafe directory)"
    committed = 0
    skipped = 0
    with os.scandir(staging) as entries:
        for entry in entries:
            data = _read_staged_file(entry.path)
            if data is None:
                skipped += 1
                continue
            if originals.get(entry.name) == data:
                continue
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            if len(content.splitlines()) > _MAX_HANDOFF_LINES:
                skipped += 1
                continue
            if not _atomic_write_bytes(handoffs / entry.name, data):
                skipped += 1
                continue
            committed += 1
    if committed == 0 and skipped == 0:
        return ""
    return f"\nhandoffs: updated {committed}, skipped {skipped}"


def _commit_handoffs_summary(
    staging: Path | None, handoffs: Path | None, originals: dict[str, bytes]
) -> str:
    if staging is None or handoffs is None:
        return ""
    return _commit_handoffs(staging, handoffs, originals)


def _stderr_with_summary(stderr: bytes, summary: str, max_bytes: int) -> str:
    data = f"{_decode(stderr)}{summary}".encode()
    if len(data) <= max_bytes:
        return data.decode()
    return data[:max_bytes].decode("utf-8", errors="ignore")


class _BaseContainerSandbox:
    _binary = ""
    _unavailable_message = ""
    _delete_on_stop = False

    def __init__(
        self,
        mounts: SandboxMounts,
        *,
        docker_image: str = "python:3.13-slim",
        max_timeout_sec: int = 600,
        max_output_bytes: int = 65536,
        network_mode: str = "none",
    ) -> None:
        self._mounts = mounts
        self._docker_image = docker_image
        self._max_timeout_sec = max_timeout_sec
        self._max_output_bytes = max_output_bytes
        self._network_mode = network_mode

    @property
    def agent_workspace_path(self) -> Path:
        return Path("/workspace")

    @property
    def agent_vault_path(self) -> Path | None:
        return Path("/vault") if self._mounts.vault_path else None

    @property
    def dispatch_command(self) -> str:
        return f"python3 {_DISPATCH_CONTAINER_PATH}"

    def _mount_specs(
        self,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
        allow_unstaged_vault_rw: bool,
    ) -> list[str]:
        """One container-runtime agnostic source:target:mode list for `-v`."""
        specs = [f"{self._mounts.workspace.resolve()}:/workspace:rw"]
        if _DISPATCH_SCRIPT.is_file():
            specs.append(f"{_DISPATCH_SCRIPT}:{_DISPATCH_CONTAINER_PATH}:ro")
        vault = self._mounts.vault_path
        if vault is not None and vault.exists():
            vault = vault.resolve()
            for name, target, mode in _VAULT_MOUNTS:
                if name in ("00_inbox", "01_handoffs"):
                    staged = (
                        inbox_mount_path if name == "00_inbox" else handoffs_mount_path
                    )
                    if staged is not None:
                        specs.append(f"{staged}:{target}:rw")
                    elif allow_unstaged_vault_rw and _is_mountable_dir(vault / name):
                        specs.append(f"{vault / name}:{target}:rw")
                    continue
                source = vault / name
                if source.exists() and not source.is_symlink():
                    specs.append(f"{source}:{target}:{mode}")
        return specs

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
    ) -> list[str]:
        raise NotImplementedError

    async def execute(
        self, command: str, timeout_sec: int
    ) -> Result[BashOutput, AppError]:
        mounts_ok = _validate_non_overlapping_mounts(self._mounts)
        if isinstance(mounts_ok, Err):
            return mounts_ok
        checked_command = _validate_command(command)
        if isinstance(checked_command, Err):
            return checked_command
        checked_timeout = validate_timeout_sec(timeout_sec, self._max_timeout_sec)
        if isinstance(checked_timeout, Err):
            return checked_timeout
        if shutil.which(self._binary) is None:
            return Err(AppError("sandbox_unavailable", self._unavailable_message))

        container_name = f"my-agents-bash-{uuid.uuid4().hex[:12]}"
        inbox: Path | None = None
        staging: Path | None = None
        inbox_originals: dict[str, bytes] = {}
        handoffs: Path | None = None
        handoffs_staging: Path | None = None
        handoffs_originals: dict[str, bytes] = {}
        try:
            if self._mounts.vault_path is not None:
                vault = self._mounts.vault_path
                inbox = vault / "00_inbox"
                if _is_mountable_dir(inbox):
                    try:
                        staging, inbox_originals = _stage_inbox(inbox)
                    except OSError as exc:
                        return Err(
                            AppError(
                                "sandbox_exec_failed",
                                "failed to stage inbox",
                                str(exc),
                            )
                        )
                handoffs = vault / "01_handoffs"
                if _is_mountable_dir(handoffs):
                    try:
                        handoffs_staging, handoffs_originals = _stage_handoffs(handoffs)
                    except OSError as exc:
                        return Err(
                            AppError(
                                "sandbox_exec_failed",
                                "failed to stage handoffs",
                                str(exc),
                            )
                        )
            argv = self._build_exec_argv(
                checked_command.value,
                container_name,
                inbox_mount_path=staging,
                handoffs_mount_path=handoffs_staging,
            )
            started = time.monotonic()
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                return Err(
                    AppError(
                        "sandbox_exec_failed",
                        f"failed to start {self._binary} container",
                        str(exc),
                    )
                )
            assert proc.stdout is not None and proc.stderr is not None
            stdout_task = asyncio.create_task(
                _read_stream_bounded(proc.stdout, self._max_output_bytes)
            )
            stderr_task = asyncio.create_task(
                _read_stream_bounded(proc.stderr, self._max_output_bytes)
            )

            try:
                await asyncio.wait_for(proc.wait(), timeout=checked_timeout.value)
            except TimeoutError:
                cleanup = await self._kill_container(container_name)
                await _reap(proc)
                if isinstance(cleanup, Err):
                    await _discard_streams(stdout_task, stderr_task)
                    return cleanup
                stdout, stderr = await _gather_output(stdout_task, stderr_task)
                summary = _commit_inbox_summary(
                    staging, inbox, inbox_originals
                ) + _commit_handoffs_summary(
                    handoffs_staging, handoffs, handoffs_originals
                )
                return Ok(
                    BashOutput(
                        stdout=_decode(stdout),
                        stderr=_stderr_with_summary(
                            stderr, summary, self._max_output_bytes
                        ),
                        exit_code=-1,
                        timed_out=True,
                        elapsed_sec=time.monotonic() - started,
                    )
                )
            except asyncio.CancelledError:
                cleanup = await self._kill_container(container_name)
                if isinstance(cleanup, Err):
                    logging.getLogger(__name__).warning(
                        "%s cleanup failed for %s: %s (%s)",
                        self._binary,
                        container_name,
                        cleanup.error.message,
                        cleanup.error.detail,
                    )
                await _reap(proc)
                await _discard_streams(stdout_task, stderr_task)
                raise
            except OSError as exc:
                cleanup = await self._kill_container(container_name)
                await _reap(proc)
                await _discard_streams(stdout_task, stderr_task)
                detail = str(exc)
                if isinstance(cleanup, Err):
                    detail += (
                        f"; cleanup: {cleanup.error.message} ({cleanup.error.detail})"
                    )
                return Err(
                    AppError(
                        "sandbox_exec_failed",
                        f"{self._binary} execution failed",
                        detail,
                    )
                )

            stdout, stderr = await _gather_output(stdout_task, stderr_task)
            summary = _commit_inbox_summary(
                staging, inbox, inbox_originals
            ) + _commit_handoffs_summary(handoffs_staging, handoffs, handoffs_originals)
            return Ok(
                BashOutput(
                    stdout=_decode(stdout),
                    stderr=_stderr_with_summary(
                        stderr, summary, self._max_output_bytes
                    ),
                    exit_code=proc.returncode if proc.returncode is not None else -1,
                    timed_out=False,
                    elapsed_sec=time.monotonic() - started,
                )
            )
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            if handoffs_staging is not None:
                shutil.rmtree(handoffs_staging, ignore_errors=True)

    async def _kill_container(self, container_name: str) -> Result[None, AppError]:
        return await _stop_container(
            self._binary, container_name, delete=self._delete_on_stop
        )


class DockerGVisorSandbox(_BaseContainerSandbox):
    _binary = "docker"
    _unavailable_message = "docker binary is not available for gVisor execution"

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
    ) -> list[str]:
        return self.build_docker_command(
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            allow_unstaged_vault_rw=False,
        )

    def build_docker_command(
        self,
        command: str,
        container_name: str,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        *,
        allow_unstaged_vault_rw: bool = True,
    ) -> list[str]:
        argv = [
            "docker",
            "run",
            "--rm",
            "--runtime=runsc",
            f"--network={self._network_mode}",
            "--name",
            container_name,
            "--workdir",
            "/workspace",
        ]
        for spec in self._mount_specs(
            inbox_mount_path, handoffs_mount_path, allow_unstaged_vault_rw
        ):
            argv.extend(["-v", spec])
        argv.extend([self._docker_image, "bash", "-lc", command])
        return argv


class AppleContainerSandbox(_BaseContainerSandbox):
    """Apple Container CLI: one Virtualization.framework microVM per run."""

    _binary = "container"
    _unavailable_message = (
        "container binary is not available for Apple Container execution"
    )
    _delete_on_stop = True

    def _build_exec_argv(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None,
        handoffs_mount_path: Path | None,
    ) -> list[str]:
        return self.build_container_command(
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            allow_unstaged_vault_rw=False,
        )

    def build_container_command(
        self,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        allow_unstaged_vault_rw: bool = False,
    ) -> list[str]:
        argv = [
            "container",
            "run",
            "--rm",
            "--progress",
            "none",
            "--network",
            self._network_mode,
            "--name",
            container_name,
            "--workdir",
            "/workspace",
        ]
        for spec in self._mount_specs(
            inbox_mount_path, handoffs_mount_path, allow_unstaged_vault_rw
        ):
            argv.extend(["-v", spec])
        argv.extend([self._docker_image, "bash", "-lc", command])
        return argv


class LocalDevSandbox:
    # shortcut: local subprocess fallback without Docker/gVisor isolation, upgrade by running with SANDBOX_MODE=gvisor  # noqa: E501
    def __init__(
        self,
        mounts: SandboxMounts,
        *,
        max_timeout_sec: int = 600,
        max_output_bytes: int = 65536,
    ) -> None:
        self._mounts = mounts
        self._max_timeout_sec = max_timeout_sec
        self._max_output_bytes = max_output_bytes

    @property
    def agent_workspace_path(self) -> Path:
        return self._mounts.workspace.resolve()

    @property
    def agent_vault_path(self) -> Path | None:
        vault = self._mounts.vault_path
        return vault.resolve() if vault is not None else None

    @property
    def dispatch_command(self) -> str:
        return f"{shlex.quote(sys.executable)} {shlex.quote(str(_DISPATCH_SCRIPT))}"

    async def execute(
        self, command: str, timeout_sec: int
    ) -> Result[BashOutput, AppError]:
        mounts_ok = _validate_non_overlapping_mounts(self._mounts)
        if isinstance(mounts_ok, Err):
            return mounts_ok
        checked_command = _validate_command(command)
        if isinstance(checked_command, Err):
            return checked_command
        checked_timeout = validate_timeout_sec(timeout_sec, self._max_timeout_sec)
        if isinstance(checked_timeout, Err):
            return checked_timeout

        started = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                "bash",
                "-lc",
                checked_command.value,
                cwd=str(self._mounts.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return Err(
                AppError("sandbox_exec_failed", "failed to start bash", str(exc))
            )

        assert proc.stdout is not None and proc.stderr is not None
        stdout_task = asyncio.create_task(
            _read_stream_bounded(proc.stdout, self._max_output_bytes)
        )
        stderr_task = asyncio.create_task(
            _read_stream_bounded(proc.stderr, self._max_output_bytes)
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=checked_timeout.value)
        except TimeoutError:
            self._kill_process_group(proc)
            await _reap(proc)
            stdout, stderr = await _gather_output(stdout_task, stderr_task)
            return Ok(
                BashOutput(
                    stdout=_decode(stdout),
                    stderr=_decode(stderr),
                    exit_code=-1,
                    timed_out=True,
                    elapsed_sec=time.monotonic() - started,
                )
            )
        except asyncio.CancelledError:
            self._kill_process_group(proc)
            await _reap(proc)
            await _gather_output(stdout_task, stderr_task)
            raise
        except OSError as exc:
            await _discard_streams(stdout_task, stderr_task)
            return Err(
                AppError("sandbox_exec_failed", "bash execution failed", str(exc))
            )

        stdout, stderr = await _gather_output(stdout_task, stderr_task)
        return Ok(
            BashOutput(
                stdout=_decode(stdout),
                stderr=_decode(stderr),
                exit_code=proc.returncode if proc.returncode is not None else -1,
                timed_out=False,
                elapsed_sec=time.monotonic() - started,
            )
        )

    def _kill_process_group(self, proc: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def create_bash_sandbox(settings: Settings) -> BashSandbox:
    mounts = SandboxMounts(
        workspace=settings.workspace_path,
        vault_path=settings.obsidian_vault_path,
    )
    if settings.sandbox_mode == "local_dev":
        return LocalDevSandbox(mounts, max_timeout_sec=settings.max_bash_timeout_sec)
    if settings.sandbox_mode == "apple_container":
        return AppleContainerSandbox(
            mounts,
            docker_image=settings.docker_image,
            max_timeout_sec=settings.max_bash_timeout_sec,
        )
    return DockerGVisorSandbox(
        mounts,
        docker_image=settings.docker_image,
        max_timeout_sec=settings.max_bash_timeout_sec,
    )
