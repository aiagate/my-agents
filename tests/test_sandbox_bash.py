"""Tests for the Bash sandbox adapters."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import my_agents.sandbox.bash as bash_module
from my_agents.config import Settings
from my_agents.result import Err, Ok
from my_agents.sandbox import (
    AppleContainerSandbox,
    DockerGVisorSandbox,
    LocalDevSandbox,
    SandboxMounts,
    create_bash_sandbox,
    validate_timeout_sec,
)

_DISPATCH_SCRIPT = (
    Path(bash_module.__file__).resolve().parents[1] / "sessions" / "dispatch.py"
)
_DISPATCH_MOUNT = f"{_DISPATCH_SCRIPT}:/opt/my-agents/dispatch.py:ro"


@pytest.mark.parametrize("timeout_sec", [0, -5, True, False, "10", 1.5])
def test_validate_timeout_sec_rejects_invalid(timeout_sec: Any) -> None:
    result = validate_timeout_sec(timeout_sec)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_timeout"


@pytest.mark.parametrize("timeout_sec", [1, 30, 600, 3600])
def test_validate_timeout_sec_accepts_int(timeout_sec: int) -> None:
    result = validate_timeout_sec(timeout_sec)

    assert isinstance(result, Ok)
    assert result.value == timeout_sec


def test_docker_command_uses_gvisor_and_no_network(tmp_workspace: Path) -> None:
    sandbox = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))

    argv = sandbox.build_docker_command("echo hi", "my-agents-test")

    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--runtime=runsc" in argv
    assert "--network=none" in argv
    assert argv[argv.index("--name") + 1] == "my-agents-test"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    assert argv[-4:] == ["python:3.13-slim", "bash", "-lc", "echo hi"]


def test_docker_mounts_self_contained_dispatch_cli(tmp_workspace: Path) -> None:
    sandbox = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))

    argv = sandbox.build_docker_command("echo hi", "c")

    mounts = [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]
    assert _DISPATCH_MOUNT in mounts
    assert sum("dispatch.py" in mount for mount in mounts) == 1
    assert sandbox.dispatch_command == "python3 /opt/my-agents/dispatch.py"


def test_dispatch_cli_runs_without_installed_package(tmp_path: Path) -> None:
    dispatch_dir = tmp_path / "dispatch"

    completed = subprocess.run(
        [
            sys.executable,
            str(_DISPATCH_SCRIPT),
            "--kind",
            "research",
            "--prompt",
            "hi",
            "--timeout-sec",
            "30",
            "--dispatch-dir",
            str(dispatch_dir),
            "--task-id",
            "cli-e2e",
        ],
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads((dispatch_dir / "cli-e2e.json").read_text(encoding="utf-8"))
    assert payload["task_id"] == "cli-e2e"
    assert payload["kind"] == "research"
    assert payload["prompt"] == "hi"
    assert payload["timeout_sec"] == 30


def test_vault_mounts_are_limited(tmp_workspace: Path, tmp_vault: Path) -> None:
    for name in (
        "00_inbox",
        "01_handoffs",
        "10_memory",
        "99_archive",
        "90_templates",
        ".git",
    ):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")

    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )
    argv = sandbox.build_docker_command("true", "c")

    mounts = [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]
    vault = tmp_vault.resolve()
    assert mounts == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        _DISPATCH_MOUNT,
        f"{vault}/00_inbox:/vault/00_inbox:rw",
        f"{vault}/01_handoffs:/vault/01_handoffs:rw",
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]
    sources = {mount.split(":")[0] for mount in mounts}
    assert str(vault) not in sources
    for denied in ("99_archive", "90_templates", ".git"):
        assert str(vault / denied) not in sources


def test_docker_omits_unstaged_vault_rw_mounts(
    tmp_workspace: Path, tmp_vault: Path
) -> None:
    for name in ("00_inbox", "01_handoffs", "10_memory"):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )
    vault = tmp_vault.resolve()

    argv = sandbox.build_docker_command("true", "c", allow_unstaged_vault_rw=False)

    mounts = [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]
    assert f"{vault}/00_inbox:/vault/00_inbox:rw" not in mounts
    assert f"{vault}/01_handoffs:/vault/01_handoffs:rw" not in mounts
    assert f"{vault}/10_memory:/vault/10_memory:ro" in mounts
    assert f"{vault}/MEMORY.md:/vault/MEMORY.md:ro" in mounts

    legacy = sandbox.build_docker_command("true", "c2")
    legacy_mounts = [legacy[i + 1] for i, value in enumerate(legacy) if value == "-v"]
    assert f"{vault}/00_inbox:/vault/00_inbox:rw" in legacy_mounts


@pytest.mark.anyio
async def test_docker_execute_mounts_only_staged_rw_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    mounted: list[tuple[Path | None, bool]] = []

    original = DockerGVisorSandbox.build_docker_command

    def spy(
        self: DockerGVisorSandbox,
        command: str,
        container_name: str,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        *,
        allow_unstaged_vault_rw: bool = True,
    ) -> list[str]:
        mounted.append((inbox_mount_path, allow_unstaged_vault_rw))
        return original(
            self,
            command,
            container_name,
            inbox_mount_path,
            handoffs_mount_path,
            allow_unstaged_vault_rw=allow_unstaged_vault_rw,
        )

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc()

    monkeypatch.setattr(DockerGVisorSandbox, "build_docker_command", spy)
    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Ok)
    staged, allowed = mounted[0]
    assert allowed is False
    assert isinstance(staged, Path)
    assert staged != inbox
    assert not staged.exists()


@pytest.mark.anyio
async def test_docker_missing_returns_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> Any:
        spawns.append(argv)
        return None

    monkeypatch.setattr("my_agents.sandbox.bash.shutil.which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("echo hi", 3600)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_unavailable"
    assert spawns == []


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


@pytest.mark.anyio
async def test_docker_timeout_kills_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    calls: list[list[str]] = []
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 5", 1)

    assert isinstance(result, Ok)
    assert result.value.timed_out is True
    assert result.value.exit_code == -1
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["docker", "kill", container_name] in calls


def _mounts(argv: list[str]) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]


def test_apple_container_command_uses_vm_flags(tmp_workspace: Path) -> None:
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    argv = sandbox.build_container_command("echo hi", "my-agents-test")

    assert argv[:3] == ["container", "run", "--rm"]
    assert argv[argv.index("--progress") + 1] == "none"
    assert argv[argv.index("--network") + 1] == "none"
    assert "--runtime=runsc" not in argv
    assert argv[argv.index("--name") + 1] == "my-agents-test"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    assert argv[-4:] == ["python:3.13-slim", "bash", "-lc", "echo hi"]


def test_apple_container_command_bounds_vault_mounts(
    tmp_workspace: Path, tmp_vault: Path
) -> None:
    for name in (
        "00_inbox",
        "01_handoffs",
        "10_memory",
        "99_archive",
        "90_templates",
        ".git",
    ):
        (tmp_vault / name).mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    argv = sandbox.build_container_command("true", "c")

    vault = tmp_vault.resolve()
    assert _mounts(argv) == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        _DISPATCH_MOUNT,
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]

    inbox_staging = tmp_workspace / "inbox-stage"
    handoffs_staging = tmp_workspace / "handoffs-stage"
    inbox_staging.mkdir()
    handoffs_staging.mkdir()
    staged = sandbox.build_container_command(
        "true",
        "c",
        inbox_mount_path=inbox_staging,
        handoffs_mount_path=handoffs_staging,
    )
    assert _mounts(staged) == [
        f"{tmp_workspace.resolve()}:/workspace:rw",
        _DISPATCH_MOUNT,
        f"{inbox_staging}:/vault/00_inbox:rw",
        f"{handoffs_staging}:/vault/01_handoffs:rw",
        f"{vault}/10_memory:/vault/10_memory:ro",
        f"{vault}/MEMORY.md:/vault/MEMORY.md:ro",
    ]
    sources = {mount.split(":")[0] for mount in _mounts(argv)}
    assert str(vault) not in sources
    assert str(vault / "00_inbox") not in sources
    assert str(vault / "01_handoffs") not in sources
    for denied in ("99_archive", "90_templates", ".git"):
        assert str(vault / denied) not in sources
    assert sandbox.agent_vault_path == Path("/vault")
    assert sandbox.dispatch_command == "python3 /opt/my-agents/dispatch.py"


@pytest.mark.anyio
async def test_apple_container_missing_returns_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> Any:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr("my_agents.sandbox.bash.shutil.which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("echo hi", 3600)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_unavailable"
    assert spawns == []


@pytest.mark.anyio
async def test_apple_container_timeout_kills_and_deletes(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 30", 1)

    assert isinstance(result, Ok)
    assert result.value.timed_out is True
    assert result.value.exit_code == -1
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls


@pytest.mark.anyio
async def test_apple_container_cancel_kills_and_deletes(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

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
                stderr=(
                    f'Error: notFound: "container with ID {argv[-1]} '
                    'not found"'.encode()
                ),
            )
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 30", 1)

    assert isinstance(result, Ok)
    assert result.value.timed_out is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stderr",
    [b"container service is not running", b"not found"],
)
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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 30", 1)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_cleanup_failed"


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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 30", 1)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_cleanup_failed"
    assert "daemon unreachable" in result.error.detail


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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_exec_failed"
    assert "wait boom" in result.error.detail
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
    original_discard = bash_module._discard_streams
    run_proc = _AlwaysWaitOsErrorProc()

    async def spy(*tasks: asyncio.Task[bytes]) -> None:
        disposed.extend(tasks)
        await original_discard(*tasks)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(list(argv))
        if argv[1] in ("kill", "delete"):
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(bash_module, "_discard_streams", spy)
    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_exec_failed"
    assert "wait boom" in result.error.detail
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ["container", "kill", container_name] in calls
    assert ["container", "delete", "--force", container_name] in calls
    assert run_proc.wait_calls >= 2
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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = AppleContainerSandbox(SandboxMounts(workspace=tmp_workspace))

    task = asyncio.create_task(sandbox.execute("sleep 30", 30))
    await asyncio.wait_for(run_proc.first_wait_started.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert run_proc.wait_calls >= 2


@pytest.mark.anyio
async def test_apple_container_handoffs_staging_failure_cleans_inbox(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (tmp_vault / "01_handoffs").mkdir()
    staged: list[Path] = []
    original = bash_module._stage_inbox

    def spy(source: Path) -> tuple[Path, dict[str, bytes]]:
        result = original(source)
        staged.append(result[0])
        return result

    def boom(source: Path) -> tuple[Path, dict[str, bytes]]:
        raise OSError("disk full")

    monkeypatch.setattr(bash_module, "_stage_inbox", spy)
    monkeypatch.setattr(bash_module, "_stage_handoffs", boom)
    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which",
        lambda name: "/opt/homebrew/bin/container",
    )
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_exec_failed"
    assert result.error.message == "failed to stage handoffs"
    assert staged
    assert not staged[0].exists()


@pytest.mark.anyio
async def test_local_dev_runs_in_workspace(tmp_workspace: Path) -> None:
    sandbox = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("echo hello && pwd && touch made.txt", 3600)

    assert isinstance(result, Ok)
    output = result.value
    assert output.exit_code == 0
    assert output.timed_out is False
    lines = output.stdout.splitlines()
    assert lines[0] == "hello"
    assert Path(lines[1]).resolve() == tmp_workspace.resolve()
    assert (tmp_workspace / "made.txt").exists()


@pytest.mark.anyio
async def test_local_dev_timeout_kills_process(tmp_workspace: Path) -> None:
    sandbox = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("sleep 5", 1)

    assert isinstance(result, Ok)
    assert result.value.timed_out is True
    assert result.value.exit_code == -1
    assert result.value.elapsed_sec < 4


@pytest.mark.anyio
async def test_empty_command_is_rejected(tmp_workspace: Path) -> None:
    sandbox = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))

    result = await sandbox.execute("  ", 5)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_command"


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["gvisor", "local_dev"])
@pytest.mark.parametrize("case", ["same", "workspace_in_vault", "vault_in_workspace"])
async def test_overlapping_workspace_and_vault_are_rejected(
    tmp_path: Path, mode: str, case: str
) -> None:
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
    mounts = SandboxMounts(workspace=workspace, vault_path=vault)
    sandbox = (
        LocalDevSandbox(mounts) if mode == "local_dev" else DockerGVisorSandbox(mounts)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Err)
    assert result.error.code == "invalid_mounts"


def test_create_bash_sandbox_selects_mode(tmp_workspace: Path, tmp_vault: Path) -> None:
    gvisor = create_bash_sandbox(
        Settings(
            sandbox_mode="gvisor",
            workspace_path=tmp_workspace,
            obsidian_vault_path=tmp_vault,
        )
    )
    local = create_bash_sandbox(
        Settings(
            sandbox_mode="local_dev",
            workspace_path=tmp_workspace,
            obsidian_vault_path=tmp_vault,
        )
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
    assert isinstance(apple, AppleContainerSandbox)


def test_agent_paths_gvisor_vs_local(tmp_workspace: Path, tmp_vault: Path) -> None:
    gvisor = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )
    local = LocalDevSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )
    gvisor_no_vault = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))
    local_no_vault = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))

    assert gvisor.agent_workspace_path == Path("/workspace")
    assert gvisor.agent_vault_path == Path("/vault")
    assert gvisor_no_vault.agent_vault_path is None
    assert local.agent_workspace_path == tmp_workspace.resolve()
    assert local.agent_vault_path == tmp_vault.resolve()
    assert local_no_vault.agent_vault_path is None


@pytest.mark.anyio
async def test_docker_inbox_staging_imports_only_new_files(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (inbox / "deleted.md").write_text("keep\n", encoding="utf-8")
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    staged: list[Path] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        mounts = [argv[i + 1] for i, value in enumerate(argv) if value == "-v"]
        source = next(
            Path(mount.split(":")[0])
            for mount in mounts
            if mount.endswith(":/vault/00_inbox:rw")
        )
        staged.append(source)
        (source / "existing.md").write_text("tampered\n", encoding="utf-8")
        (source / "deleted.md").unlink()
        (source / "new.md").write_text("new\n", encoding="utf-8")
        (source / "escape.md").symlink_to("/etc/passwd")
        (source / "nested").mkdir()
        (source / "nested" / "deep.md").write_text("deep\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Ok)
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"
    assert (inbox / "deleted.md").read_text(encoding="utf-8") == "keep\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    assert not (inbox / "escape.md").exists()
    assert not (inbox / "nested").exists()
    assert staged and not staged[0].exists()
    assert "imported 1" in result.value.stderr
    assert "skipped 3" in result.value.stderr


@pytest.mark.anyio
async def test_docker_handoffs_staging_enforces_40_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    handoffs = tmp_vault / "01_handoffs"
    handoffs.mkdir()
    (handoffs / "existing.md").write_text("original\n", encoding="utf-8")
    (handoffs / "blocked.md").write_text("keep\n", encoding="utf-8")
    staged: list[Path] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        mounts = [argv[i + 1] for i, value in enumerate(argv) if value == "-v"]
        source = next(
            Path(mount.split(":")[0])
            for mount in mounts
            if mount.endswith(":/vault/01_handoffs:rw")
        )
        staged.append(source)
        (source / "existing.md").write_text("updated\n", encoding="utf-8")
        (source / "blocked.md").write_text(
            "\n".join(f"line {index}" for index in range(41)), encoding="utf-8"
        )
        (source / "short.md").write_text(
            "\n".join(f"line {index}" for index in range(40)), encoding="utf-8"
        )
        (source / "long.md").write_text(
            "\n".join(f"line {index}" for index in range(41)), encoding="utf-8"
        )
        (source / "escape.md").symlink_to("/etc/passwd")
        return _FakeProc()

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Ok)
    assert (handoffs / "existing.md").read_text(encoding="utf-8") == "updated\n"
    assert (handoffs / "blocked.md").read_text(encoding="utf-8") == "keep\n"
    short_lines = (handoffs / "short.md").read_text(encoding="utf-8").splitlines()
    assert short_lines == [f"line {index}" for index in range(40)]
    assert not (handoffs / "long.md").exists()
    assert not (handoffs / "escape.md").exists()
    assert staged and not staged[0].exists()
    assert "handoffs: updated 2, skipped 3" in result.value.stderr


def test_docker_skips_symlinked_handoffs_mount(
    tmp_workspace: Path, tmp_vault: Path
) -> None:
    target = tmp_vault / "10_memory"
    target.mkdir()
    (tmp_vault / "MEMORY.md").write_text("memory\n", encoding="utf-8")
    (tmp_vault / "01_handoffs").symlink_to(target, target_is_directory=True)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    argv = sandbox.build_docker_command("true", "c")

    mounts = [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]
    assert not any(mount.endswith(":/vault/01_handoffs:rw") for mount in mounts)


@pytest.mark.anyio
async def test_docker_inbox_fifo_replacement_does_not_block(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        mounts = [argv[i + 1] for i, value in enumerate(argv) if value == "-v"]
        source = next(
            Path(mount.split(":")[0])
            for mount in mounts
            if mount.endswith(":/vault/00_inbox:rw")
        )
        staged = source / "existing.md"
        staged.unlink()
        os.mkfifo(staged)
        (source / "new.md").write_text("new\n", encoding="utf-8")
        return _FakeProc(stderr=b"z" * 120)

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault),
    )

    result = await asyncio.wait_for(sandbox.execute("true", 5), timeout=2)

    assert isinstance(result, Ok)
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    assert result.value.stderr == "z" * 120 + "\ninbox: imported 1, skipped 1"


@pytest.mark.anyio
async def test_local_dev_returns_full_output(tmp_workspace: Path) -> None:
    sandbox = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))
    result = await sandbox.execute(
        "head -c 150000 /dev/zero | tr '\\000' x; "
        "head -c 150000 /dev/zero | tr '\\000' y >&2; echo cause >&2; exit 1",
        5,
    )

    assert isinstance(result, Ok)
    assert result.value.exit_code == 1
    assert result.value.stdout == "x" * 150000
    assert result.value.stderr == "y" * 150000 + "cause\n"


@pytest.mark.anyio
async def test_docker_cancel_kills_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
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

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(SandboxMounts(workspace=tmp_workspace))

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
async def test_local_cancel_kills_process_group(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path
) -> None:
    killed: list[int] = []
    original = LocalDevSandbox._kill_process_group

    def tracking(self: LocalDevSandbox, proc: asyncio.subprocess.Process) -> None:
        killed.append(proc.pid)
        original(self, proc)

    monkeypatch.setattr(LocalDevSandbox, "_kill_process_group", tracking)
    sandbox = LocalDevSandbox(SandboxMounts(workspace=tmp_workspace))

    task = asyncio.create_task(sandbox.execute("sleep 30", 30))
    await asyncio.sleep(0.2)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert killed


@pytest.mark.anyio
async def test_docker_untouched_inbox_files_emit_no_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, tmp_vault: Path
) -> None:
    inbox = tmp_vault / "00_inbox"
    inbox.mkdir()
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc()

    monkeypatch.setattr(
        "my_agents.sandbox.bash.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    sandbox = DockerGVisorSandbox(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault)
    )

    result = await sandbox.execute("true", 5)

    assert isinstance(result, Ok)
    assert result.value.stderr == ""
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"


def test_read_staged_file_uses_nonblock_when_swapped_to_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / "entry.md"
    staged.write_text("original\n", encoding="utf-8")
    real_lstat = os.lstat

    def swap_after_lstat(path: Any) -> os.stat_result:
        stat_result = real_lstat(path)
        if Path(path) == staged:
            staged.unlink()
            os.mkfifo(staged)
        return stat_result

    monkeypatch.setattr("my_agents.sandbox.bash.os.lstat", swap_after_lstat)

    assert bash_module._read_staged_file(str(staged)) is None
