"""Container sandbox mounts plus live Apple Container microVM tests."""

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from my_agents.execution.sandbox import AppleContainerSandbox, DockerGVisorSandbox

_DEFAULT_IMAGE = os.environ.get("MY_AGENTS_LIVE_IMAGE", "python:3.12-slim")


def _container_ready() -> bool:
    binary = shutil.which("container")
    if binary is None:
        return False
    try:
        status = subprocess.run(
            [binary, "system", "status"],
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return status.returncode == 0


requires_container = pytest.mark.skipif(not _container_ready(), reason="Apple Container CLI is not running")


def _mounts(argv: list[str]) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == "-v"]


@pytest.mark.parametrize("runtime", [DockerGVisorSandbox, AppleContainerSandbox])
def test_container_mounts_single_vault_rw(
    tmp_path: Path, runtime: type[DockerGVisorSandbox | AppleContainerSandbox]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    vault = tmp_path / "vault"
    vault.mkdir()
    sandbox = runtime(workspace, vault_path=vault)

    argv = sandbox._build_exec_argv("true", "c")

    assert _mounts(argv) == [
        f"{workspace.resolve()}:/workspace:rw",
        f"{vault.resolve()}:/vault:rw",
    ]


@pytest.mark.parametrize("runtime", [DockerGVisorSandbox, AppleContainerSandbox])
def test_container_rejects_symlink_vault(
    tmp_path: Path, runtime: type[DockerGVisorSandbox | AppleContainerSandbox]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = tmp_path / "real-vault"
    target.mkdir()
    link = tmp_path / "vault-link"
    link.symlink_to(target, target_is_directory=True)
    sandbox = runtime(workspace, vault_path=link)

    argv = sandbox._build_exec_argv("true", "c")

    assert _mounts(argv) == [f"{workspace.resolve()}:/workspace:rw"]
    assert sandbox.agent_vault_path is None


@pytest.mark.parametrize("runtime", [DockerGVisorSandbox, AppleContainerSandbox])
def test_container_expands_tilde_vault_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: type[DockerGVisorSandbox | AppleContainerSandbox]
) -> None:
    home = tmp_path / "home"
    vault = home / "vault"
    vault.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(home))
    sandbox = runtime(workspace, vault_path=Path("~/vault"))

    argv = sandbox._build_exec_argv("true", "c")

    assert sandbox.agent_vault_path == Path("/vault")
    assert _mounts(argv) == [
        f"{workspace.resolve()}:/workspace:rw",
        f"{vault.resolve()}:/vault:rw",
    ]


@pytest.mark.parametrize("runtime", [DockerGVisorSandbox, AppleContainerSandbox])
def test_container_agent_vault_path_is_none_when_vault_not_mounted(
    tmp_path: Path, runtime: type[DockerGVisorSandbox | AppleContainerSandbox]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = runtime(workspace, vault_path=tmp_path / "missing-vault")

    assert sandbox.agent_vault_path is None
    assert _mounts(sandbox._build_exec_argv("true", "c")) == [f"{workspace.resolve()}:/workspace:rw"]


@requires_container
def test_live_basic_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host-only\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(workspace, docker_image=_DEFAULT_IMAGE)

    result = asyncio.run(
        sandbox.execute(
            f"pwd; cat {outside} 2>&1 || echo outside-missing; printf out; printf err >&2; exit 3",
            120,
        )
    )

    assert result.exit_code == 3
    assert result.timed_out is False
    assert result.stdout.splitlines()[0] == "/workspace"
    assert "outside-missing" in result.stdout
    assert "host-only" not in result.stdout
    assert result.stderr == "err"


@requires_container
def test_live_network_is_attached(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = AppleContainerSandbox(workspace, docker_image=_DEFAULT_IMAGE)

    result = asyncio.run(
        sandbox.execute(
            "python3 -c \"import os; print(sorted(n for n in os.listdir('/sys/class/net') if n != 'lo'))\"",
            120,
        )
    )

    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() != "[]"


@requires_container
def test_live_vault_single_rw_mount(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    vault = tmp_path / "vault"
    (vault / "raw").mkdir(parents=True)
    (vault / "raw" / "existing.md").write_text("original\n", encoding="utf-8")
    (vault / "delete-me.md").write_text("gone\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(workspace, vault_path=vault, docker_image=_DEFAULT_IMAGE)

    command = (
        "echo updated > /vault/raw/existing.md; "
        "rm -f /vault/delete-me.md; "
        "mkdir -p /vault/memory/l2 && echo topic > /vault/memory/l2/topic.md"
    )

    result = asyncio.run(sandbox.execute(command, 120))

    assert result.exit_code == 0, result.stderr
    assert (vault / "raw" / "existing.md").read_text(encoding="utf-8") == "updated\n"
    assert not (vault / "delete-me.md").exists()
    assert (vault / "memory" / "l2" / "topic.md").read_text(encoding="utf-8") == "topic\n"
