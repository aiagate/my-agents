"""Bash sandboxes: local dev subprocess, Docker/gVisor and Apple Container microVMs.

Only the local adapter runs on the host and is not an isolation boundary. The
container adapters mount the workspace read-write at ``/workspace`` and expose a
bounded slice of the vault at ``/vault``: ``00_inbox``, ``01_handoffs`` and
``USER.md`` are staged and committed back. Non-UTF-8 or unsafe entries are skipped,
and deletions never propagate. ``10_memory``, ``MEMORY.md`` and ``TOOLS.md`` are read-only.
"""

import asyncio
import logging
import os
import shutil
import signal
import stat
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any

from my_agents.config import Settings
from my_agents.execution.models import BashResult

_DEFAULT_IMAGE = "python:3.13-slim"
_VAULT_MOUNTS: tuple[tuple[str, str, str], ...] = (
    ("00_inbox", "/vault/00_inbox", "rw"),
    ("01_handoffs", "/vault/01_handoffs", "rw"),
    ("10_memory", "/vault/10_memory", "ro"),
    ("MEMORY.md", "/vault/MEMORY.md", "ro"),
    ("TOOLS.md", "/vault/TOOLS.md", "ro"),
    ("USER.md", "/vault/USER.md", "rw"),
)


def mounted_vault_notes(root: Path) -> Iterator[Path]:
    """Yield Markdown files in the shared sandbox view used by heartbeat."""
    for name, _, mode in _VAULT_MOUNTS:
        source = root / name
        if name.endswith(".md"):
            if source.is_file(follow_symlinks=False):
                yield source
        elif _is_mountable_dir(source):
            # Writable directories are staged one level deep. Read-only mounts expose the tree.
            paths = source.glob("*.md") if mode == "rw" else source.rglob("*.md")
            yield from (path for path in paths if path.is_file(follow_symlinks=False))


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


def _is_mountable_dir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


# ---------------------------------------------------------------------------
# Local dev sandbox
# ---------------------------------------------------------------------------


class BashSandbox:
    """Run commands on the host. Local dev only: the workspace is not a boundary."""

    def __init__(
        self,
        workspace_path: Path,
        default_timeout_sec: int = 120,
        *,
        vault_path: Path | None = None,
    ) -> None:
        self.workspace_path = workspace_path
        self.default_timeout_sec = default_timeout_sec
        self.vault_path = vault_path

    @property
    def agent_workspace_path(self) -> Path:
        return self.workspace_path.expanduser().resolve()

    @property
    def agent_vault_path(self) -> Path | None:
        return self.vault_path.expanduser().resolve() if self.vault_path is not None else None

    async def execute(self, command: str, timeout_sec: int | None = None, cwd: Path | None = None) -> BashResult:
        _validate_non_overlapping_mounts(self.workspace_path, self.vault_path)
        command = _validate_command(command)
        timeout = _resolve_timeout(timeout_sec, self.default_timeout_sec)
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        start = monotonic()
        spawn = asyncio.create_task(
            asyncio.create_subprocess_shell(
                command,
                cwd=cwd or self.workspace_path,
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


# Local dev adapter used by the factory; kept as an alias for the former name.
LocalDevSandbox = BashSandbox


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


# ---------------------------------------------------------------------------
# Container runtime helpers
# ---------------------------------------------------------------------------


async def _read_stream_bounded(stream: asyncio.StreamReader, max_bytes: int) -> bytes:
    """Drain a pipe to EOF, keeping only the first max_bytes."""
    head = bytearray()
    while chunk := await stream.read(65536):
        if len(head) < max_bytes:
            head.extend(chunk[: max_bytes - len(head)])
    return bytes(head)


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


# ---------------------------------------------------------------------------
# Vault staging: import/commit without propagating deletions
# ---------------------------------------------------------------------------


def _read_fd(fd: int) -> bytes:
    chunks: list[bytes] = []
    while chunk := os.read(fd, 65536):
        chunks.append(chunk)
    return b"".join(chunks)


def _read_staged_file(path: str) -> bytes | None:
    """Read a regular file without following symlinks or blocking on FIFOs."""
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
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


def _stage_regular_files(source: Path, prefix: str) -> tuple[Path, dict[str, bytes]]:
    """Copy top-level regular files into a per-run staging dir for rw mounting."""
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


type VaultWriteCallback = Callable[[Path, os.stat_result | None, os.stat_result], None]


def _atomic_write_bytes(path: Path, data: bytes, on_write: VaultWriteCallback) -> bool:
    """Replace a regular file atomically; refuse to write through a symlink."""
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            return False
        fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            after = os.fstat(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        return False
    on_write(path, before, after)
    return True


def _create_exclusive(path: Path, data: bytes, on_write: VaultWriteCallback) -> bool:
    """Create a new file only if it does not exist yet."""
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o644)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            after = os.fstat(handle.fileno())
    except OSError:
        return False
    on_write(path, None, after)
    return True


def _commit_inbox_files(staging: Path, inbox: Path, originals: dict[str, bytes], on_write: VaultWriteCallback) -> str:
    """Import new or edited inbox files; deletions never propagate."""
    if inbox.is_symlink() or not inbox.is_dir():
        return "\ninbox: skipped (unsafe directory)"
    imported = 0
    updated = 0
    skipped = 0
    with os.scandir(staging) as entries:
        for entry in entries:
            data = _read_staged_file(entry.path)
            if data is None:
                skipped += 1
                continue
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            original = originals.get(entry.name)
            if original == data:
                continue
            target = inbox / entry.name
            if original is None:
                if _create_exclusive(target, data, on_write):
                    imported += 1
                else:
                    skipped += 1
                continue
            # Only replace an unchanged host file, so a concurrent edit survives.
            if _read_staged_file(str(target)) != original:
                skipped += 1
                continue
            if _atomic_write_bytes(target, data, on_write):
                updated += 1
            else:
                skipped += 1
    if imported == 0 and updated == 0 and skipped == 0:
        return ""
    return f"\ninbox: imported {imported}, updated {updated}, skipped {skipped}"


def _commit_handoffs(staging: Path, handoffs: Path, originals: dict[str, bytes], on_write: VaultWriteCallback) -> str:
    """Copy new or changed staged handoffs back; deletions never propagate."""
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
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            original = originals.get(entry.name)
            if original == data:
                continue
            target = handoffs / entry.name
            if original is None:
                if _create_exclusive(target, data, on_write):
                    committed += 1
                else:
                    skipped += 1
                continue
            if _read_staged_file(str(target)) != original:
                skipped += 1
                continue
            if _atomic_write_bytes(target, data, on_write):
                committed += 1
            else:
                skipped += 1
    if committed == 0 and skipped == 0:
        return ""
    return f"\nhandoffs: updated {committed}, skipped {skipped}"


def _commit_staged(
    inbox_staging: Path | None,
    inbox: Path | None,
    inbox_originals: dict[str, bytes],
    handoffs_staging: Path | None,
    handoffs: Path | None,
    handoffs_originals: dict[str, bytes],
    user_staging: Path | None,
    user: Path | None,
    user_original: bytes | None,
    on_write: VaultWriteCallback,
) -> str:
    summary = ""
    if inbox_staging is not None and inbox is not None:
        summary += _commit_inbox_files(inbox_staging, inbox, inbox_originals, on_write)
    if handoffs_staging is not None and handoffs is not None:
        summary += _commit_handoffs(handoffs_staging, handoffs, handoffs_originals, on_write)
    if user_staging is not None and user is not None and user_original is not None:
        data = _read_staged_file(str(user_staging))
        if data is not None and data != user_original:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                return summary + "\nUSER.md: skipped (invalid UTF-8)"
            if _read_staged_file(str(user)) != user_original or not _atomic_write_bytes(user, data, on_write):
                summary += "\nUSER.md: skipped (host file changed or unavailable)"
    return summary


# ---------------------------------------------------------------------------
# Container sandboxes
# ---------------------------------------------------------------------------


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
        self.on_vault_write: VaultWriteCallback = lambda path, before, after: None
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
        user: Path | None = None
        user_staging: Path | None = None
        user_original: bytes | None = None
        try:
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
                user = self.vault_path / "USER.md"
                user_original = _read_staged_file(str(user))
                if user_original is not None:
                    user_staging = Path(tempfile.mkdtemp(prefix="my-agents-user-")) / "USER.md"
                    user_staging.write_bytes(user_original)
            argv = self._build_exec_argv(
                command,
                container_name,
                inbox_mount_path=inbox_staging,
                handoffs_mount_path=handoffs_staging,
                user_mount_path=user_staging,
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
                proc = await asyncio.shield(spawn)
            except asyncio.CancelledError:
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
                await asyncio.wait_for(proc.wait(), timeout=timeout)
            except TimeoutError:
                cleanup_error: RuntimeError | None = None
                try:
                    await self._kill_container(container_name)
                except RuntimeError as exc:
                    cleanup_error = exc
                await _reap(proc)
                if cleanup_error is not None:
                    await _discard_streams(stdout_task, stderr_task)
                    raise cleanup_error from None
                stdout, stderr = await _gather_output_tasks(stdout_task, stderr_task)
                summary = _commit_staged(
                    inbox_staging,
                    inbox,
                    inbox_originals,
                    handoffs_staging,
                    handoffs,
                    handoffs_originals,
                    user_staging,
                    user,
                    user_original,
                    self.on_vault_write,
                )
                return BashResult(
                    stdout=_decode(stdout),
                    stderr=_decode(stderr) + summary,
                    exit_code=-1,
                    timed_out=True,
                    duration_ms=round((monotonic() - started) * 1000),
                )
            except asyncio.CancelledError:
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

            stdout, stderr = await _gather_output_tasks(stdout_task, stderr_task)
            summary = _commit_staged(
                inbox_staging,
                inbox,
                inbox_originals,
                handoffs_staging,
                handoffs,
                handoffs_originals,
                user_staging,
                user,
                user_original,
                self.on_vault_write,
            )
            return BashResult(
                stdout=_decode(stdout),
                stderr=_decode(stderr) + summary,
                exit_code=proc.returncode if proc.returncode is not None else -1,
                timed_out=False,
                duration_ms=round((monotonic() - started) * 1000),
            )
        finally:
            if user_staging is not None:
                shutil.rmtree(user_staging.parent, ignore_errors=True)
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


def create_bash_sandbox(settings: Settings) -> BashSandbox | DockerGVisorSandbox | AppleContainerSandbox:
    """Pick the adapter from settings. ``gvisor`` is the default isolation mode."""
    workspace = settings.workspace_path
    vault = getattr(settings, "obsidian_vault_path", None)
    image = getattr(settings, "docker_image", _DEFAULT_IMAGE)
    mode = getattr(settings, "sandbox_mode", "gvisor")
    if mode == "local_dev":
        return BashSandbox(workspace, vault_path=vault)
    if mode == "apple_container":
        return AppleContainerSandbox(workspace, vault_path=vault, docker_image=image)
    if mode == "gvisor":
        return DockerGVisorSandbox(workspace, vault_path=vault, docker_image=image)
    raise ValueError(f"unknown sandbox_mode: {mode}")
