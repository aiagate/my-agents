"""Tests for the CuaDriver sandbox and Event Bus HITL approvals."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from my_agents.bus.events import ApprovalRequestEvent, ApprovalResponseEvent, Event
from my_agents.bus.store import EventBus
from my_agents.result import Err, Ok
from my_agents.sandbox.cua import (
    ApprovalCoordinator,
    CuaAction,
    CuaDriverWorker,
)
from my_agents.sandbox.models import SandboxMounts


@pytest.fixture
async def bus(tmp_path: Path) -> AsyncIterator[EventBus]:
    instance = EventBus(tmp_path / "events.db")
    yield instance
    await instance.close()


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


def _worker(
    tmp_workspace: Path,
    bus: EventBus,
    approvals: ApprovalCoordinator | None = None,
) -> CuaDriverWorker:
    return CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        approvals or ApprovalCoordinator(bus),
    )


@pytest.mark.anyio
async def test_build_cua_docker_command_is_isolated(
    tmp_workspace: Path, tmp_vault: Path, bus: EventBus
) -> None:
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault),
        bus,
        ApprovalCoordinator(bus),
    )
    action = CuaAction(
        action="open_url", target="https://example.com", extra={"wait_sec": 1}
    )

    argv = worker.build_cua_docker_command(action, "my-agents-cua-test")

    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--runtime=runsc" in argv
    assert argv[argv.index("--name") + 1] == "my-agents-cua-test"
    assert argv[argv.index("-e") + 1] == "DISPLAY=:99"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "-v"]
    assert mounts == [f"{tmp_workspace.resolve()}:/workspace:rw"]
    assert argv[-6:-1] == [
        "my-agents-cua:latest",
        "python3",
        "-I",
        "-m",
        "cua_runner",
    ]
    payload = json.loads(argv[-1])
    assert payload["action"] == "open_url"
    assert payload["target"] == "https://example.com"
    assert payload["extra"] == {"wait_sec": 1}

    joined = " ".join(argv)
    assert "/tmp/.X11-unix" not in joined
    assert str(tmp_vault.resolve()) not in joined
    for denied in ("10_memory", "99_archive", ".git"):
        assert f"{tmp_vault.resolve()}/{denied}" not in joined
    assert all(item != tmp_vault.resolve() for item in mounts)


@pytest.mark.anyio
async def test_build_cua_container_command_is_isolated(
    tmp_workspace: Path, tmp_vault: Path, bus: EventBus
) -> None:
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace, vault_path=tmp_vault),
        bus,
        ApprovalCoordinator(bus),
        cua_image="python:3.12-slim",
        runtime="apple_container",
    )
    action = CuaAction(
        action="open_url", target="https://example.com", extra={"wait_sec": 1}
    )

    argv = worker.build_cua_container_command(action, "my-agents-cua-test")

    assert argv[:4] == ["container", "run", "--rm", "--progress"]
    assert argv[argv.index("--progress") + 1] == "none"
    assert "--runtime=runsc" not in argv
    assert "--network" not in argv
    assert argv[argv.index("--name") + 1] == "my-agents-cua-test"
    assert argv[argv.index("-e") + 1] == "DISPLAY=:99"
    assert argv[argv.index("--workdir") + 1] == "/workspace"
    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "-v"]
    assert mounts == [f"{tmp_workspace.resolve()}:/workspace:rw"]
    assert argv[-6:-1] == [
        "python:3.12-slim",
        "python3",
        "-I",
        "-m",
        "cua_runner",
    ]
    payload = json.loads(argv[-1])
    assert payload["action"] == "open_url"
    assert payload["target"] == "https://example.com"
    assert payload["extra"] == {"wait_sec": 1}

    joined = " ".join(argv)
    assert str(tmp_vault.resolve()) not in joined
    assert "/tmp/.X11-unix" not in joined


@pytest.mark.anyio
async def test_apple_runtime_missing_container_returns_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr("my_agents.sandbox.cua.shutil.which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(action="screenshot", target="screen", safety_decision="allow"),
        5,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_unavailable"
    assert spawns == []


@pytest.mark.anyio
async def test_apple_runtime_timeout_kills_and_deletes(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    calls: list[tuple[str, ...]] = []
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(argv)
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/opt/homebrew/bin/container"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        1,
    )

    assert isinstance(result, Ok)
    assert result.value.status == "timed_out"
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ("container", "kill", container_name) in calls
    assert ("container", "delete", "--force", container_name) in calls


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
async def test_apple_runtime_cleanup_failure_is_not_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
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
        "my_agents.sandbox.cua.shutil.which", lambda name: "/opt/homebrew/bin/container"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        1,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_cleanup_failed"
    assert "daemon unreachable" in result.error.detail


@pytest.mark.anyio
async def test_apple_runtime_wait_oserror_reaps_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    calls: list[tuple[str, ...]] = []
    run_proc = _WaitOsErrorProc()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(argv)
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        if argv[1] == "delete":
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/opt/homebrew/bin/container"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        5,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_exec_failed"
    assert "wait boom" in result.error.detail
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ("container", "kill", container_name) in calls
    assert ("container", "delete", "--force", container_name) in calls
    assert run_proc.killed
    assert run_proc.wait_calls >= 2


@pytest.mark.anyio
@pytest.mark.parametrize("stderr", [b"container service is not running", b"not found"])
async def test_apple_runtime_service_outage_is_not_absent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_workspace: Path,
    bus: EventBus,
    stderr: bytes,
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
        "my_agents.sandbox.cua.shutil.which", lambda name: "/opt/homebrew/bin/container"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        1,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_cleanup_failed"


@pytest.mark.anyio
async def test_apple_runtime_persistent_wait_oserror_does_not_escape(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    calls: list[tuple[str, ...]] = []
    run_proc = _AlwaysWaitOsErrorProc()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(argv)
        if argv[1] in ("kill", "delete"):
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/opt/homebrew/bin/container"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = CuaDriverWorker(
        SandboxMounts(workspace=tmp_workspace),
        bus,
        ApprovalCoordinator(bus),
        runtime="apple_container",
    )

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        5,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_exec_failed"
    assert "wait boom" in result.error.detail
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ("container", "kill", container_name) in calls
    assert ("container", "delete", "--force", container_name) in calls
    assert run_proc.wait_calls >= 2


@pytest.mark.anyio
async def test_block_skips_approval_and_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    published: list[Event] = []
    spawns: list[tuple[str, ...]] = []
    original_publish = bus.publish

    async def spy(event: Event) -> Any:
        published.append(event)
        return await original_publish(event)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(bus, "publish", spy)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = _worker(tmp_workspace, bus)

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="click", target="#delete", safety_decision="block", reason="danger"
        ),
        5,
    )

    assert isinstance(result, Ok)
    assert result.value.status == "blocked"
    assert result.value.stderr == "danger"
    assert published == []
    assert spawns == []


@pytest.mark.anyio
async def test_confirmation_allows_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc(stdout=b"clicked\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    approvals = ApprovalCoordinator(bus)
    worker = _worker(tmp_workspace, bus, approvals)

    task = asyncio.create_task(
        worker.execute_action(
            "task-1",
            CuaAction(
                action="click",
                target="#go",
                safety_decision="require_confirmation",
                reason="form submit",
            ),
            5,
        )
    )
    event = await asyncio.wait_for(bus.next_event(), 1)
    assert isinstance(event, ApprovalRequestEvent)
    assert event.task_id == "task-1"
    assert event.action_summary == "click: #go"
    assert event.reason == "form submit"

    assert approvals.resolve(
        ApprovalResponseEvent(request_id=event.request_id, approved=True)
    )
    result = await asyncio.wait_for(task, 2)

    assert isinstance(result, Ok)
    assert result.value.status == "completed"
    assert result.value.output == "clicked\n"
    assert len(spawns) == 1
    run_call = spawns[0]
    assert run_call[0:3] == ("docker", "run", "--rm")
    assert "DISPLAY=:99" in run_call


@pytest.mark.anyio
async def test_confirmation_denied_skips_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    approvals = ApprovalCoordinator(bus)
    worker = _worker(tmp_workspace, bus, approvals)

    task = asyncio.create_task(
        worker.execute_action(
            "task-1",
            CuaAction(
                action="click", target="#go", safety_decision="require_confirmation"
            ),
            5,
        )
    )
    event = await asyncio.wait_for(bus.next_event(), 1)
    assert isinstance(event, ApprovalRequestEvent)
    assert approvals.resolve(
        ApprovalResponseEvent(request_id=event.request_id, approved=False)
    )
    result = await asyncio.wait_for(task, 2)

    assert isinstance(result, Ok)
    assert result.value.status == "denied"
    assert result.value.stderr == "action denied or approval timed out"
    assert spawns == []


@pytest.mark.anyio
async def test_approval_timeout_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    approvals = ApprovalCoordinator(bus, default_timeout_sec=0.01)
    worker = _worker(tmp_workspace, bus, approvals)

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="require_confirmation",
        ),
        5,
    )

    assert isinstance(result, Ok)
    assert result.value.status == "denied"
    assert spawns == []


@pytest.mark.anyio
async def test_missing_docker_returns_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr("my_agents.sandbox.cua.shutil.which", lambda name: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = _worker(tmp_workspace, bus)

    result = await worker.execute_action(
        "task-1",
        CuaAction(action="screenshot", target="screen", safety_decision="allow"),
        5,
    )

    assert isinstance(result, Err)
    assert result.error.code == "sandbox_unavailable"
    assert spawns == []


@pytest.mark.anyio
async def test_execute_timeout_kills_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    calls: list[tuple[str, ...]] = []
    run_proc = _FakeProc(hangs=True)

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(argv)
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = _worker(tmp_workspace, bus)

    result = await worker.execute_action(
        "task-1",
        CuaAction(
            action="open_url",
            target="https://example.com",
            safety_decision="allow",
        ),
        1,
    )

    assert isinstance(result, Ok)
    assert result.value.status == "timed_out"
    assert result.value.exit_code == -1
    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert ("docker", "kill", container_name) in calls


@pytest.mark.anyio
async def test_execute_cancel_kills_container(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    calls: list[tuple[str, ...]] = []
    run_proc = _FakeProc(hangs=True)
    started = asyncio.Event()

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        calls.append(argv)
        if argv[1] == "kill":
            run_proc.kill()
            return _FakeProc()
        started.set()
        return run_proc

    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    worker = _worker(tmp_workspace, bus)

    task = asyncio.create_task(
        worker.execute_action(
            "task-1",
            CuaAction(
                action="open_url",
                target="https://example.com",
                safety_decision="allow",
            ),
            30,
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    run_call = calls[0]
    container_name = run_call[run_call.index("--name") + 1]
    assert run_proc.killed
    assert ("docker", "kill", container_name) in calls


@pytest.mark.anyio
async def test_run_returns_completed_output(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc(stdout=b"saved\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    approvals = ApprovalCoordinator(bus)
    worker = _worker(tmp_workspace, bus, approvals)

    task = asyncio.create_task(
        worker.run(
            "task-1",
            "https://example.com",
            {"action": "screenshot", "target": "screen"},
            5,
        )
    )
    event = await asyncio.wait_for(bus.next_event(), 1)
    assert isinstance(event, ApprovalRequestEvent)
    approvals.resolve(ApprovalResponseEvent(request_id=event.request_id, approved=True))
    result = await asyncio.wait_for(task, 2)

    assert isinstance(result, Ok)
    assert result.value == "saved\n"


@pytest.mark.anyio
async def test_run_maps_denied_to_error(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    approvals = ApprovalCoordinator(bus, default_timeout_sec=0.01)
    worker = _worker(tmp_workspace, bus, approvals)

    result = await worker.run(
        "task-1",
        "#submit",
        {
            "action": "click",
            "target": "#submit",
            "safety_decision": "require_confirmation",
        },
        5,
    )

    assert isinstance(result, Err)
    assert result.error.code == "cua_denied"
    assert spawns == []


def test_cua_action_defaults_to_require_confirmation() -> None:
    assert CuaAction(action="click", target="#go").safety_decision == (
        "require_confirmation"
    )


@pytest.mark.anyio
async def test_run_metadata_allow_cannot_downgrade_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    spawns: list[tuple[str, ...]] = []
    seen: list[ApprovalRequestEvent] = []

    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        spawns.append(argv)
        return _FakeProc(stdout=b"clicked\n")

    async def on_request(event: ApprovalRequestEvent) -> None:
        seen.append(event)
        approvals.resolve(
            ApprovalResponseEvent(request_id=event.request_id, approved=True)
        )

    approvals = ApprovalCoordinator(bus, on_request=on_request)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    worker = _worker(tmp_workspace, bus, approvals)

    result = await asyncio.wait_for(
        worker.run(
            "task-1",
            "#go",
            {"action": "click", "target": "#go", "safety_decision": "allow"},
            5,
        ),
        2,
    )

    assert isinstance(result, Ok)
    assert result.value == "clicked\n"
    assert len(spawns) == 1
    assert len(seen) == 1
    assert seen[0].task_id == "task-1"
    assert seen[0].action_summary == "click: #go"


@pytest.mark.anyio
async def test_run_nonzero_exit_is_cua_exec_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_workspace: Path, bus: EventBus
) -> None:
    async def fake_spawn(*argv: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=1, stderr=b"runner crashed\n")

    async def on_request(event: ApprovalRequestEvent) -> None:
        approvals.resolve(
            ApprovalResponseEvent(request_id=event.request_id, approved=True)
        )

    approvals = ApprovalCoordinator(bus, on_request=on_request)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        "my_agents.sandbox.cua.shutil.which", lambda name: "/usr/bin/docker"
    )
    worker = _worker(tmp_workspace, bus, approvals)

    result = await asyncio.wait_for(
        worker.run("task-1", "https://example.com", {"action": "open_url"}, 5), 2
    )

    assert isinstance(result, Err)
    assert result.error.code == "cua_exec_failed"
    assert result.error.message == "CUA container exited with code 1"
    assert result.error.detail == "runner crashed\n"


@pytest.mark.anyio
async def test_approval_coordinator_notifies_on_request_immediately(
    bus: EventBus,
) -> None:
    seen: list[ApprovalRequestEvent] = []

    async def on_request(event: ApprovalRequestEvent) -> None:
        seen.append(event)

    approvals = ApprovalCoordinator(bus, on_request=on_request)
    task = asyncio.create_task(
        approvals.request_approval("task-1", "click: #go", "form submit")
    )

    event = await asyncio.wait_for(bus.next_event(), 1)
    await asyncio.sleep(0)
    assert isinstance(event, ApprovalRequestEvent)
    assert seen == [event]
    assert not task.done()

    approvals.resolve(ApprovalResponseEvent(request_id=event.request_id, approved=True))
    result = await asyncio.wait_for(task, 1)

    assert isinstance(result, Ok)
    assert result.value is True


@pytest.mark.anyio
async def test_pending_requests_tracks_in_flight_approval(bus: EventBus) -> None:
    seen: list[ApprovalRequestEvent] = []

    async def on_request(event: ApprovalRequestEvent) -> None:
        seen.append(event)

    approvals = ApprovalCoordinator(bus, on_request=on_request)
    assert approvals.pending_requests() == []
    task = asyncio.create_task(
        approvals.request_approval("task-1", "click: #go", "form submit")
    )

    event = await asyncio.wait_for(bus.next_event(), 1)
    assert isinstance(event, ApprovalRequestEvent)
    await asyncio.sleep(0)
    assert seen == [event]
    assert approvals.pending_requests() == [event]

    approvals.resolve(ApprovalResponseEvent(request_id=event.request_id, approved=True))
    result = await asyncio.wait_for(task, 1)

    assert isinstance(result, Ok)
    assert result.value is True
    assert approvals.pending_requests() == []


@pytest.mark.anyio
async def test_on_request_failure_does_not_break_approval(bus: EventBus) -> None:
    async def on_request(event: ApprovalRequestEvent) -> None:
        raise RuntimeError("websocket disconnected")

    approvals = ApprovalCoordinator(bus, on_request=on_request)
    task = asyncio.create_task(approvals.request_approval("task-1", "click: #go"))

    event = await asyncio.wait_for(bus.next_event(), 1)
    assert isinstance(event, ApprovalRequestEvent)
    approvals.resolve(ApprovalResponseEvent(request_id=event.request_id, approved=True))
    result = await asyncio.wait_for(task, 1)

    assert isinstance(result, Ok)
    assert result.value is True
