"""Tests for the Bash sandboxes: local dev, Docker/gVisor and Apple Container."""

import asyncio
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from my_agents import timing
from my_agents.config import Settings
from my_agents.execution.sandbox import (
    AppleContainerSandbox,
    BashSandbox,
    DockerGVisorSandbox,
    LocalDevSandbox,
    create_bash_sandbox,
    staging,
    validate_timeout_sec,
)
from my_agents.execution.sandbox import container as container_module

# ---------------------------------------------------------------------------
# Timeout and command validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timeout_sec", [0, -5, True, False, "10", 1.5])
def test_validate_timeout_sec_rejects_invalid(timeout_sec: Any) -> None:
    with pytest.raises(ValueError):
        validate_timeout_sec(timeout_sec)


@pytest.mark.parametrize("timeout_sec", [1, 30, 600, 3600, 10**9])
def test_validate_timeout_sec_accepts_positive_int_without_upper_limit(timeout_sec: int) -> None:
    assert validate_timeout_sec(timeout_sec) == timeout_sec


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


def _mounts(argv: list[str]) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]


def test_docker_command_uses_gvisor_and_default_network(tmp_workspace: Path) -> None:
    sandbox = DockerGVisorSandbox(tmp_workspace)

    argv = sandbox.build_docker_command("echo hi", "my-agents-test")

    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--runtime=runsc" in argv
    assert not any(arg.startswith("--network") for arg in argv)
    assert argv[argv.index("--name") + 1] == "my-agents-test"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    assert argv[-4:] == ["python:3.13-slim", "bash", "-lc", "echo hi"]


def test_docker_mounts_workspace_rw_and_vault_read_only(tmp_workspace: Path, tmp_vault: Path) -> None:
    for name in ("00_inbox", "01_handoffs", "10_memory", "99_archive", "90_templates", ".git"):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    argv = sandbox.build_docker_command("true", "c")

    vault = tmp_vault.resolve()
    assert _mounts(argv) == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]
    sources = {mount.split(":")[0] for mount in _mounts(argv)}
    assert str(vault) not in sources
    for denied in ("00_inbox", "01_handoffs", "99_archive", "90_templates", ".git"):
        assert str(vault / denied) not in sources


def test_docker_mounts_staged_vault_rw_dirs(tmp_workspace: Path, tmp_vault: Path) -> None:
    for name in ("00_inbox", "01_handoffs", "10_memory"):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    inbox_staging = tmp_workspace / "inbox-stage"
    handoffs_staging = tmp_workspace / "handoffs-stage"
    inbox_staging.mkdir()
    handoffs_staging.mkdir()
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    argv = sandbox.build_docker_command(
        "true",
        "c",
        inbox_mount_path=inbox_staging,
        handoffs_mount_path=handoffs_staging,
    )

    vault = tmp_vault.resolve()
    assert _mounts(argv) == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        f"{inbox_staging}:/vault/00_inbox:rw",
        f"{handoffs_staging}:/vault/01_handoffs:rw",
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]
    assert str(vault / "00_inbox") not in {mount.split(":")[0] for mount in _mounts(argv)}


def test_apple_container_command_uses_vm_flags(tmp_workspace: Path) -> None:
    sandbox = AppleContainerSandbox(tmp_workspace)

    argv = sandbox.build_container_command("echo hi", "my-agents-test")

    assert argv[:3] == ["container", "run", "--rm"]
    assert argv[argv.index("--progress") + 1] == "none"
    assert "--network" not in argv
    assert "--runtime=runsc" not in argv
    assert argv[argv.index("--name") + 1] == "my-agents-test"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    assert argv[-4:] == ["python:3.13-slim", "bash", "-lc", "echo hi"]


def test_apple_container_bounds_vault_mounts(tmp_workspace: Path, tmp_vault: Path) -> None:
    for name in ("00_inbox", "01_handoffs", "10_memory", "99_archive", "90_templates", ".git"):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(tmp_workspace, vault_path=tmp_vault)

    argv = sandbox.build_container_command("true", "c")

    vault = tmp_vault.resolve()
    assert _mounts(argv) == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]
    assert sandbox.agent_workspace_path == Path("/workspace")
    assert sandbox.agent_vault_path == Path("/vault")


@pytest.mark.parametrize("runtime", [DockerGVisorSandbox, AppleContainerSandbox])
def test_only_user_note_is_writable_among_allowlisted_vault_notes(
    tmp_workspace: Path, tmp_vault: Path, runtime: type[DockerGVisorSandbox | AppleContainerSandbox]
) -> None:
    allowed = {"MEMORY.md": "ro", "TOOLS.md": "ro", "USER.md": "rw"}
    for name in (*allowed, "SOUL.md", "AGENTS.md", "IDENTITY.md", "PROACTIVE_PREFERENCES.md"):
        (tmp_vault / name).touch()
    sandbox = runtime(tmp_workspace, vault_path=tmp_vault)

    def mounts() -> list[str]:
        if isinstance(sandbox, DockerGVisorSandbox):
            return _mounts(sandbox.build_docker_command("true", "c", user_mount_path=tmp_vault / "USER.md"))
        return _mounts(sandbox.build_container_command("true", "c", user_mount_path=tmp_vault / "USER.md"))

    workspace = f"{tmp_workspace.resolve()}:/workspace:rw"
    assert mounts() == [
        workspace,
        *(f"{tmp_vault.resolve()}/{name}:/vault/{name}:{mode}" for name, mode in allowed.items()),
    ]

    for name in allowed:
        (tmp_vault / name).unlink()
    (tmp_vault / "TOOLS.md").symlink_to(tmp_vault / "SOUL.md")
    user = tmp_vault / "USER.md"
    user.symlink_to(tmp_vault / "SOUL.md")
    assert mounts() == [workspace]
    user.unlink()
    user.mkdir()
    os.mkfifo(tmp_vault / "MEMORY.md")
    assert mounts() == [workspace]


def test_symlinked_handoffs_dir_is_never_mounted(tmp_workspace: Path, tmp_vault: Path) -> None:
    target = tmp_vault / "10_memory"
    target.mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    (tmp_vault / "00_inbox").mkdir()
    (tmp_vault / "01_handoffs").symlink_to(target, target_is_directory=True)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    argv = sandbox.build_docker_command("true", "c")

    assert not any(mount.endswith(":/vault/01_handoffs:rw") for mount in _mounts(argv))
    assert not any(mount.endswith(":/vault/00_inbox:rw") for mount in _mounts(argv))


# ---------------------------------------------------------------------------
# Container execution with fake processes
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(
        self,
        *,
        returncode: int = 0,
        hangs: bool = False,
        stdout: bytes = b"",
        stderr: bytes = b"",
    ) -> None:
        self._returncode = returncode
        self._hangs = hangs
        self.returncode: int | None = None
        self.killed = False
        self.stdout = _make_stream(stdout)
        self.stderr = _make_stream(stderr)

    async def wait(self) -> int:
        if self._hangs and not self.killed:
            await asyncio.sleep(30)
        if self.returncode is None:
            self.returncode = self._returncode
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def _make_stream(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


@pytest.fixture
def timing_logs() -> Iterator[list[str]]:
    records: list[str] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = Handler()
    old_level = timing._LOG.level
    timing._LOG.addHandler(handler)
    timing._LOG.setLevel(logging.INFO)
    try:
        yield records
    finally:
        timing._LOG.removeHandler(handler)
        timing._LOG.setLevel(old_level)


def _timing_entries(records: list[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in records]


class _TimedProc(_FakeProc):
    def __init__(self, *, wait_delay: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._wait_delay = wait_delay

    async def wait(self) -> int:
        if self._wait_delay:
            await asyncio.sleep(self._wait_delay)
            self._wait_delay = 0.0
        return await super().wait()


@pytest.mark.anyio
async def test_apple_container_timing_spans_are_separate_and_redacted(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path, timing_logs: list[str]
) -> None:
    (tmp_vault / "00_inbox").mkdir()
    (tmp_vault / "00_inbox" / "note.md").write_text("dummy note\n", encoding="utf-8")
    run_proc = _TimedProc(wait_delay=0.05, stdout=b"SECRET_OUTPUT", stderr=b"SECRET_ERROR")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] in ("kill", "delete"):
            return _FakeProc()
        await asyncio.sleep(0.03)
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("echo SECRET_COMMAND", 5)

    assert result.stdout == "SECRET_OUTPUT"
    assert result.stderr == "SECRET_ERROR"
    assert result.exit_code == 0
    entries = _timing_entries(timing_logs)
    assert [entry["span"] for entry in entries] == [
        "sandbox_prepare",
        "sandbox_host_cli_spawn",
        "sandbox_container_run_combined",
        "sandbox_finalize",
        "sandbox_host_cleanup",
    ]
    by_span = {entry["span"]: entry for entry in entries}
    assert by_span["sandbox_host_cli_spawn"]["duration_ms"] >= 20
    assert by_span["sandbox_container_run_combined"]["duration_ms"] >= 40
    assert all(entry["tool"] == "execute_bash" for entry in entries)
    text = "\n".join(timing_logs)
    for secret in ("SECRET_COMMAND", "SECRET_OUTPUT", "SECRET_ERROR", "note.md", "dummy note"):
        assert secret not in text


class _TimeoutWaitProc(_FakeProc):
    def __init__(self) -> None:
        super().__init__(stdout=b"partial\n")
        self.wait_calls = 0

    async def wait(self) -> int:
        self.wait_calls += 1
        if self.wait_calls == 1:
            raise TimeoutError
        return await super().wait()


@pytest.mark.anyio
async def test_apple_container_timing_separates_timeout_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, timing_logs: list[str]
) -> None:
    run_proc = _TimeoutWaitProc()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] == "kill":
            await asyncio.sleep(0.03)
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            await asyncio.sleep(0.03)
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    result = await sandbox.execute("sleep 30", 1)

    assert result.timed_out is True
    assert result.exit_code == -1
    assert result.stdout == "partial\n"
    entries = _timing_entries(timing_logs)
    assert [entry["span"] for entry in entries] == [
        "sandbox_prepare",
        "sandbox_host_cli_spawn",
        "sandbox_container_run_combined",
        "sandbox_cleanup",
        "sandbox_finalize",
        "sandbox_host_cleanup",
    ]
    by_span = {entry["span"]: entry for entry in entries}
    assert by_span["sandbox_container_run_combined"]["status"] == "error"
    assert by_span["sandbox_cleanup"]["status"] == "ok"
    assert by_span["sandbox_cleanup"]["duration_ms"] >= 40
    assert all(entry["tool"] == "execute_bash" for entry in entries)


@pytest.mark.anyio
async def test_docker_missing_returns_runtime_error(monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> Any:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="docker binary is not available"):
        await sandbox.execute("echo hi", 3600)

    assert spawns == []


@pytest.mark.anyio
async def test_apple_container_missing_returns_runtime_error(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> Any:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="container binary is not available"):
        await sandbox.execute("echo hi", 3600)

    assert spawns == []


@pytest.mark.anyio
async def test_docker_timeout_kills_container(monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path) -> None:
    calls: list[list[str]] = []
    run_proc = _FakeProc(hangs=True, stdout=b"partial\n")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace)

    result = await sandbox.execute("sleep 5", 1)

    assert result.timed_out is True
    assert result.exit_code == -1
    assert result.stdout == "partial\n"
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["docker", "kill", container_name] in calls


@pytest.mark.anyio
async def test_docker_cancel_kills_container(monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path) -> None:
    calls: list[list[str]] = []
    run_proc = _FakeProc(hangs=True)
    started = asyncio.Event()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        started.set()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace)

    task = asyncio.create_task(sandbox.execute("sleep 30", 30))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert run_proc.killed
    assert ["docker", "kill", container_name] in calls


@pytest.mark.anyio
async def test_apple_container_timeout_kills_and_deletes(monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path) -> None:
    calls: list[list[str]] = []
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    result = await sandbox.execute("sleep 30", 1)

    assert result.timed_out is True
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls


@pytest.mark.anyio
async def test_apple_container_cancel_kills_and_deletes(monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path) -> None:
    calls: list[list[str]] = []
    run_proc = _FakeProc(hangs=True)
    started = asyncio.Event()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc()
        started.set()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    task = asyncio.create_task(sandbox.execute("sleep 30", 30))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert run_proc.killed
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls


class _WaitOsErrorProc(_FakeProc):
    """Raise OSError on the first wait() to exercise failure teardown."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.wait_calls = 0

    async def wait(self) -> int:
        self.wait_calls += 1
        if self.wait_calls == 1:
            raise OSError("wait boom")
        return await super().wait()


class _AlwaysWaitOsErrorProc(_FakeProc):
    """Raise OSError on every wait() so reaping itself fails."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.wait_calls = 0

    async def wait(self) -> int:
        self.wait_calls += 1
        raise OSError("wait boom")


@pytest.mark.anyio
async def test_apple_container_delete_not_found_is_success(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc(
                returncode=1,
                stderr=(f'Error: notFound: "container with ID {argv[-1]} not found"').encode(),
            )
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    result = await sandbox.execute("sleep 30", 1)

    assert result.timed_out is True


@pytest.mark.anyio
@pytest.mark.parametrize("stderr", [b"container service is not running", b"not found"])
async def test_apple_container_service_outage_is_not_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, stderr: bytes
) -> None:
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc(returncode=1, stderr=stderr)
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="failed to clean up"):
        await sandbox.execute("sleep 30", 1)


@pytest.mark.anyio
async def test_apple_container_cleanup_failure_is_not_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc(returncode=1, stderr=b"daemon unreachable")
        if argv[1] == "delete":
            return _FakeProc(returncode=1, stderr=b"daemon unreachable")
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="daemon unreachable"):
        await sandbox.execute("sleep 30", 1)


@pytest.mark.anyio
async def test_apple_container_wait_oserror_reaps_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    calls: list[list[str]] = []
    run_proc = _WaitOsErrorProc()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="wait boom"):
        await sandbox.execute("true", 5)

    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls
    assert run_proc.killed
    assert run_proc.wait_calls >= 2


@pytest.mark.anyio
async def test_apple_container_persistent_wait_oserror_does_not_escape(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    calls: list[list[str]] = []
    disposed: list[asyncio.Task[bytes]] = []
    original_discard = container_module._discard_streams
    run_proc = _AlwaysWaitOsErrorProc()

    async def spy(*tasks: asyncio.Task[bytes]) -> None:
        disposed.extend(tasks)
        await original_discard(*tasks)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] in ("kill", "delete"):
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module, "_discard_streams", spy)
    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    with pytest.raises(RuntimeError, match="wait boom"):
        await sandbox.execute("true", 5)

    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls
    assert len(disposed) == 2
    assert all(task.done() for task in disposed)


class _CancelThenWaitOsErrorProc(_FakeProc):
    """Block on first wait(); raise OSError when reaped after cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.wait_calls = 0
        self.first_wait_started = asyncio.Event()

    async def wait(self) -> int:
        self.wait_calls += 1
        if self.wait_calls == 1:
            self.first_wait_started.set()
            await asyncio.sleep(30)
        raise OSError("wait boom")


@pytest.mark.anyio
async def test_apple_container_cancel_with_wait_oserror_keeps_cancelled(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    run_proc = _CancelThenWaitOsErrorProc()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        if argv[1] in ("kill", "delete"):
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(tmp_workspace)

    task = asyncio.create_task(sandbox.execute("sleep 30", 30))
    await asyncio.wait_for(run_proc.first_wait_started.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert run_proc.wait_calls >= 2


@pytest.mark.anyio
async def test_handoffs_staging_failure_cleans_inbox(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (tmp_vault / "01_handoffs").mkdir()
    staged: list[Path] = []
    original = container_module._stage_regular_files

    def fake(source: Path, prefix: str) -> tuple[Path, dict[str, bytes]]:
        if "handoffs" in prefix:
            raise OSError("disk full")
        result = original(source, prefix)
        staged.append(result[0])
        return result

    monkeypatch.setattr(container_module, "_stage_regular_files", fake)
    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/opt/homebrew/bin/container")
    sandbox = AppleContainerSandbox(tmp_workspace, vault_path=tmp_vault)

    with pytest.raises(RuntimeError, match="failed to stage handoffs"):
        await sandbox.execute("true", 5)

    assert staged
    assert not staged[0].exists()


# ---------------------------------------------------------------------------
# Vault staging: import, atomic commit, no deletion propagation
# ---------------------------------------------------------------------------


def _mount_source(argv: list[str], target: str) -> Path:
    return next(Path(mount.split(":")[0]) for mount in _mounts(argv) if mount.endswith(f":{target}"))


@pytest.mark.anyio
@pytest.mark.parametrize("concurrent_edit", [False, True])
async def test_user_note_staging_preserves_concurrent_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path, concurrent_edit: bool
) -> None:
    user = tmp_vault / "USER.md"
    user.write_text("original", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/USER.md:rw")
        assert source.parent != user.parent
        assert source.read_text(encoding="utf-8") == "original"
        source.write_text("updated", encoding="utf-8")
        if concurrent_edit:
            user.write_text("concurrent", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)
    result = await sandbox.execute("true", 5)

    assert user.read_text(encoding="utf-8") == ("concurrent" if concurrent_edit else "updated")
    assert ("USER.md: skipped" in result.stderr) == concurrent_edit


@pytest.mark.anyio
async def test_inbox_staging_imports_new_and_updated_files(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (inbox / "deleted.md").write_text("keep\n", encoding="utf-8")
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    staged: list[Path] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/00_inbox:rw")
        staged.append(source)
        (source / "existing.md").write_text("tampered\n", encoding="utf-8")
        (source / "deleted.md").unlink()
        (source / "new.md").write_text("new\n", encoding="utf-8")
        (source / "escape.md").symlink_to("/etc/passwd")
        (source / "nested").mkdir()
        (source / "nested" / "deep.md").write_text("deep\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert (inbox / "existing.md").read_text(encoding="utf-8") == "tampered\n"
    assert (inbox / "deleted.md").read_text(encoding="utf-8") == "keep\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    assert not (inbox / "escape.md").exists()
    assert not (inbox / "nested").exists()
    assert staged and not staged[0].exists()
    assert "inbox: imported 1, updated 1, skipped 2" in result.stderr


@pytest.mark.anyio
async def test_inbox_staging_keeps_concurrent_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/00_inbox:rw")
        (source / "existing.md").write_text("staged\n", encoding="utf-8")
        (inbox / "existing.md").write_text("host\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert (inbox / "existing.md").read_text(encoding="utf-8") == "host\n"
    assert "inbox: imported 0, updated 0, skipped 1" in result.stderr


@pytest.mark.anyio
async def test_inbox_rejects_invalid_utf8(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/00_inbox:rw")
        (source / "bad.md").write_bytes(b"\xff\xfe broken\n")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert not (inbox / "bad.md").exists()
    assert "inbox: imported 0, updated 0, skipped 1" in result.stderr


@pytest.mark.anyio
async def test_handoffs_staging_commits_changed_files_without_line_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    handoffs = tmp_vault / "01_handoffs"
    handoffs.mkdir()
    (handoffs / "existing.md").write_text("original\n", encoding="utf-8")
    (handoffs / "keep.md").write_text("keep\n", encoding="utf-8")
    staged: list[Path] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/01_handoffs:rw")
        staged.append(source)
        (source / "existing.md").write_text("updated\n", encoding="utf-8")
        (source / "long.md").write_text("\n".join(f"line {index}" for index in range(400)), encoding="utf-8")
        (source / "short.md").write_text("\n".join(f"line {index}" for index in range(40)), encoding="utf-8")
        (source / "escape.md").symlink_to("/etc/passwd")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert (handoffs / "existing.md").read_text(encoding="utf-8") == "updated\n"
    assert (handoffs / "keep.md").read_text(encoding="utf-8") == "keep\n"
    short_lines = (handoffs / "short.md").read_text(encoding="utf-8").splitlines()
    assert short_lines == [f"line {index}" for index in range(40)]
    long_lines = (handoffs / "long.md").read_text(encoding="utf-8").splitlines()
    assert long_lines == [f"line {index}" for index in range(400)]
    assert not (handoffs / "escape.md").exists()
    assert staged and not staged[0].exists()
    assert "handoffs: updated 3, skipped 1" in result.stderr


@pytest.mark.anyio
async def test_handoffs_staging_keeps_concurrent_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    handoffs = tmp_vault / "01_handoffs"
    handoffs.mkdir()
    (handoffs / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/01_handoffs:rw")
        (source / "existing.md").write_text("staged\n", encoding="utf-8")
        (handoffs / "existing.md").write_text("host\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert (handoffs / "existing.md").read_text(encoding="utf-8") == "host\n"
    assert "handoffs: updated 0, skipped 1" in result.stderr


@pytest.mark.anyio
async def test_handoffs_reject_invalid_utf8(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    handoffs = tmp_vault / "01_handoffs"
    handoffs.mkdir()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/01_handoffs:rw")
        (source / "bad.md").write_bytes(b"\xff\xfe broken\n")
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert not (handoffs / "bad.md").exists()
    assert "handoffs: updated 0, skipped 1" in result.stderr


@pytest.mark.anyio
async def test_inbox_swapped_to_symlink_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    outside = tmp_workspace / "outside"
    outside.mkdir()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/00_inbox:rw")
        (source / "new.md").write_text("new\n", encoding="utf-8")
        inbox.rename(tmp_workspace / "moved-inbox")
        inbox.symlink_to(outside, target_is_directory=True)
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert list(outside.iterdir()) == []
    assert "inbox: skipped (unsafe directory)" in result.stderr


@pytest.mark.anyio
async def test_inbox_fifo_replacement_does_not_block(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        source = _mount_source(list(argv), "/vault/00_inbox:rw")
        staged = source / "existing.md"
        staged.unlink()
        os.mkfifo(staged)
        (source / "new.md").write_text("new\n", encoding="utf-8")
        return _FakeProc(stderr=b"z" * 120)

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await asyncio.wait_for(sandbox.execute("true", 5), timeout=2)

    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    assert result.stderr == "z" * 120 + "\ninbox: imported 1, updated 0, skipped 1"


@pytest.mark.anyio
async def test_untouched_inbox_files_emit_no_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc()

    monkeypatch.setattr(container_module.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)

    result = await sandbox.execute("true", 5)

    assert result.stderr == ""
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"


def test_read_staged_file_uses_nonblock_when_swapped_to_fifo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    staged = tmp_path / "entry.md"
    staged.write_text("original\n", encoding="utf-8")
    real_lstat = os.lstat

    def swap_after_lstat(path: Any) -> os.stat_result:
        stat_result = real_lstat(path)
        if Path(path) == staged:
            staged.unlink()
            os.mkfifo(staged)
        return stat_result

    monkeypatch.setattr(staging.os, "lstat", swap_after_lstat)

    assert staging._read_staged_file(str(staged)) is None


# ---------------------------------------------------------------------------
# Local dev sandbox
# ---------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def sandbox(tmp_workspace: Path) -> BashSandbox:
    return BashSandbox(tmp_workspace, default_timeout_sec=5)


@pytest.mark.anyio
async def test_local_runs_on_host_in_workspace(sandbox: BashSandbox, tmp_workspace: Path) -> None:
    result = await sandbox.execute("printf hi; pwd")

    assert result.stdout == f"hi{tmp_workspace}\n"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.duration_ms >= 0


@pytest.mark.anyio
async def test_local_reports_stderr_and_exit_code(sandbox: BashSandbox) -> None:
    result = await sandbox.execute("echo out; echo err >&2; exit 3")

    assert result.stdout == "out\n"
    assert result.stderr == "err\n"
    assert result.exit_code == 3
    assert result.timed_out is False


@pytest.mark.anyio
async def test_local_creates_missing_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "nested" / "workspace"
    sandbox = BashSandbox(workspace)

    result = await sandbox.execute("pwd")

    assert workspace.is_dir()
    assert result.stdout.strip() == str(workspace)


@pytest.mark.anyio
@pytest.mark.parametrize("command", ["", "   \n"])
async def test_local_rejects_empty_command(sandbox: BashSandbox, command: str) -> None:
    with pytest.raises(ValueError):
        await sandbox.execute(command)


@pytest.mark.anyio
@pytest.mark.parametrize("timeout_sec", [0, -1, True, "5", 1.5])
async def test_local_rejects_invalid_timeout(sandbox: BashSandbox, timeout_sec: Any) -> None:
    with pytest.raises(ValueError):
        await sandbox.execute("true", timeout_sec=timeout_sec)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_local_timeout_kills_child_processes(sandbox: BashSandbox, tmp_path: Path) -> None:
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
async def test_local_cancel_raises_and_kills_process_group(sandbox: BashSandbox, tmp_path: Path) -> None:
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


@pytest.mark.anyio
async def test_local_returns_full_output(tmp_workspace: Path) -> None:
    sandbox = BashSandbox(tmp_workspace)
    result = await sandbox.execute(
        "head -c 150000 /dev/zero | tr '\\000' x; head -c 150000 /dev/zero | tr '\\000' y >&2; echo cause >&2; exit 1",
        5,
    )

    assert result.exit_code == 1
    assert result.stdout == "x" * 150000
    assert result.stderr == "y" * 150000 + "cause\n"


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["gvisor", "local_dev"])
@pytest.mark.parametrize("case", ["same", "workspace_in_vault", "vault_in_workspace"])
async def test_overlapping_workspace_and_vault_are_rejected(tmp_path: Path, mode: str, case: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    vault = tmp_path / "vault"
    vault.mkdir()
    if case == "same":
        vault = workspace
    elif case == "workspace_in_vault":
        vault = tmp_path
    else:
        vault = workspace / "vault"
    sandbox = (
        BashSandbox(workspace, vault_path=vault)
        if mode == "local_dev"
        else DockerGVisorSandbox(workspace, vault_path=vault)
    )

    with pytest.raises(ValueError, match="must not overlap"):
        await sandbox.execute("true", 5)


# ---------------------------------------------------------------------------
# Factory and agent paths
# ---------------------------------------------------------------------------


def test_create_bash_sandbox_selects_mode(tmp_workspace: Path, tmp_vault: Path) -> None:
    gvisor = create_bash_sandbox(
        Settings(sandbox_mode="gvisor", workspace_path=tmp_workspace, obsidian_vault_path=tmp_vault)
    )
    local = create_bash_sandbox(
        Settings(sandbox_mode="local_dev", workspace_path=tmp_workspace, obsidian_vault_path=tmp_vault)
    )
    apple = create_bash_sandbox(
        Settings(
            sandbox_mode="apple_container",
            workspace_path=tmp_workspace,
            obsidian_vault_path=tmp_vault,
        )
    )

    assert isinstance(gvisor, DockerGVisorSandbox)
    assert isinstance(local, LocalDevSandbox)
    assert isinstance(local, BashSandbox)
    assert isinstance(apple, AppleContainerSandbox)
    assert gvisor.workspace_path == tmp_workspace
    assert gvisor.docker_image == "python:3.13-slim"


def test_create_bash_sandbox_defaults_to_isolation(tmp_workspace: Path) -> None:
    sandbox = create_bash_sandbox(Settings(workspace_path=tmp_workspace))

    assert isinstance(sandbox, DockerGVisorSandbox)
    assert sandbox.workspace_path == tmp_workspace


def test_direct_bash_sandbox_construction_stays_local(tmp_workspace: Path) -> None:
    sandbox = BashSandbox(tmp_workspace)

    assert sandbox.workspace_path == tmp_workspace
    assert sandbox.agent_workspace_path == tmp_workspace.resolve()
    assert sandbox.agent_vault_path is None


def test_agent_paths_gvisor_vs_local(tmp_workspace: Path, tmp_vault: Path) -> None:
    gvisor = DockerGVisorSandbox(tmp_workspace, vault_path=tmp_vault)
    local = BashSandbox(tmp_workspace, vault_path=tmp_vault)
    gvisor_no_vault = DockerGVisorSandbox(tmp_workspace)
    local_no_vault = BashSandbox(tmp_workspace)

    assert gvisor.agent_workspace_path == Path("/workspace")
    assert gvisor.agent_vault_path == Path("/vault")
    assert gvisor_no_vault.agent_vault_path is None
    assert local.agent_workspace_path == tmp_workspace.resolve()
    assert local.agent_vault_path == tmp_vault.resolve()
    assert local_no_vault.agent_vault_path is None
