"""Live Apple Container microVM tests for the Bash sandbox (skipped without a runtime)."""

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from my_agents.execution.sandbox import AppleContainerSandbox

# Prefer an image already cached locally; override with MY_AGENTS_LIVE_IMAGE.
_IMAGE = os.environ.get("MY_AGENTS_LIVE_IMAGE", "python:3.12-slim")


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


pytestmark = pytest.mark.skipif(not _container_ready(), reason="Apple Container CLI is not running")


def test_live_basic_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host-only\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(workspace, docker_image=_IMAGE)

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


def test_live_network_is_attached(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = AppleContainerSandbox(workspace, docker_image=_IMAGE)

    result = asyncio.run(
        sandbox.execute(
            "python3 -c \"import os; print(sorted(n for n in os.listdir('/sys/class/net') if n != 'lo'))\"",
            120,
        )
    )

    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() != "[]"


def test_live_vault_boundaries_and_staging(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    vault = tmp_path / "vault"
    for name in ("00_inbox", "01_handoffs", "10_memory", "99_archive"):
        (vault / name).mkdir(parents=True)
    memory_note = vault / "10_memory" / "existing.md"
    memory_note.write_text("long-term\n", encoding="utf-8")
    index = vault / "MEMORY.md"
    index.write_text("memory\n", encoding="utf-8")
    user = vault / "USER.md"
    user.write_text("original\n", encoding="utf-8")
    inbox = vault / "00_inbox"
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (inbox / "deleted.md").write_text("keep\n", encoding="utf-8")
    handoffs = vault / "01_handoffs"
    sandbox = AppleContainerSandbox(workspace, vault_path=vault, docker_image=_IMAGE)

    command = (
        "echo evil > /vault/10_memory/evil.md 2>/dev/null; "
        "rm -f /vault/10_memory/existing.md 2>/dev/null; "
        "echo updated > /vault/USER.md; "
        "echo hacked > /vault/MEMORY.md 2>/dev/null; "
        "[ -e /vault/99_archive ] && echo leaked:99_archive || echo absent:99_archive; "
        "echo tampered > /vault/00_inbox/existing.md; "
        "rm -f /vault/00_inbox/deleted.md; "
        "mkdir -p /vault/00_inbox/sub && echo nested > /vault/00_inbox/sub/deep.md; "
        "echo new > /vault/00_inbox/new.md; "
        "python3 -c \"open('/vault/01_handoffs/long.md','w').write("
        "''.join(f'line {i}\\n' for i in range(45)))\""
    )

    result = asyncio.run(sandbox.execute(command, 120))

    assert result.exit_code == 0, result.stderr
    assert "absent:99_archive" in result.stdout
    assert "leaked:99_archive" not in result.stdout
    assert memory_note.read_text(encoding="utf-8") == "long-term\n"
    assert not (vault / "10_memory" / "evil.md").exists()
    assert user.read_text(encoding="utf-8") == "updated\n"
    assert index.read_text(encoding="utf-8") == "memory\n"
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "tampered\n"
    assert not (inbox / "deleted.md").exists()
    assert (inbox / "sub" / "deep.md").read_text(encoding="utf-8") == "nested\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    long_lines = (handoffs / "long.md").read_text(encoding="utf-8").splitlines()
    assert long_lines == [f"line {index}" for index in range(45)]
