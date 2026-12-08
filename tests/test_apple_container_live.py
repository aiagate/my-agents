"""Live Apple Container tests: real Linux microVMs across Phase 1-3 DoD."""

import asyncio
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.bus.events import ApprovalRequestEvent, ApprovalResponseEvent
from my_agents.bus.store import EventBus
from my_agents.config import Settings
from my_agents.harness import validate_chat_history
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.memory import parse_note
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import (
    AppleContainerSandbox,
    ApprovalCoordinator,
    CuaAction,
    CuaDriverWorker,
    SandboxMounts,
)

_IMAGE = "python:3.12-slim"
_VAULT_RULE = "テスト規約 XYZ を常に守る"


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


pytestmark = pytest.mark.skipif(
    not _container_ready(), reason="Apple Container CLI is not running"
)


def _container_names() -> set[str]:
    listed = subprocess.run(
        ["container", "ls", "-a"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert listed.returncode == 0, f"container ls -a failed: {listed.stderr}"
    names: set[str] = set()
    for line in listed.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            names.add(parts[0])
    return names


_TRACKED_CONTAINERS: set[str] = set()


@pytest.fixture(autouse=True)
def _track_containers(monkeypatch: pytest.MonkeyPatch) -> None:
    bash_original = AppleContainerSandbox.build_container_command
    cua_original = CuaDriverWorker.build_cua_container_command

    def track_bash(
        self: AppleContainerSandbox,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        allow_unstaged_vault_rw: bool = False,
    ) -> list[str]:
        _TRACKED_CONTAINERS.add(container_name)
        return bash_original(
            self,
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            allow_unstaged_vault_rw=allow_unstaged_vault_rw,
        )

    def track_cua(
        self: CuaDriverWorker, action: CuaAction, container_name: str
    ) -> list[str]:
        _TRACKED_CONTAINERS.add(container_name)
        return cua_original(self, action, container_name)

    monkeypatch.setattr(AppleContainerSandbox, "build_container_command", track_bash)
    monkeypatch.setattr(CuaDriverWorker, "build_cua_container_command", track_cua)


def _settings(tmp_path: Path, name: str, *, vault: Path | None = None) -> Settings:
    return Settings(
        workspace_path=tmp_path / f"{name}-workspace",
        db_path=tmp_path / f"{name}.db",
        obsidian_vault_path=vault or tmp_path / f"{name}-vault",
        sandbox_mode="apple_container",
        docker_image=_IMAGE,
        max_context_tokens=8000,
        max_bash_timeout_sec=60,
    )


def _response(*tool_calls: ToolCall, text: str = "") -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=text, tool_calls=tool_calls))


def _final(text: str) -> Ok[LLMResponse]:
    return _response(text=text)


def _bash(command: str, call_id: str = "call-1") -> Ok[LLMResponse]:
    return _response(
        ToolCall(
            id=call_id,
            name="execute_bash",
            arguments={"command": command, "timeout_sec": 60},
        )
    )


class ScriptedLLM:
    def __init__(self, responses: list[Result[LLMResponse, AppError]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        assert isinstance(validate_chat_history(messages[1:]), Ok)
        return self._responses.pop(0)


def _tool_stdouts(messages: list[dict[str, Any]]) -> list[str]:
    stdouts: list[str] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, str):
            continue
        try:
            output = json.loads(content)
        except ValueError:
            continue
        if isinstance(output, dict) and isinstance(output.get("stdout"), str):
            stdouts.append(output["stdout"])
    return stdouts


def test_live_basic_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host-only\n", encoding="utf-8")
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace), docker_image=_IMAGE
    )

    async def run() -> Any:
        return await sandbox.execute(
            "pwd; "
            f"cat {outside} 2>&1 || echo outside-missing; "
            "printf out; printf err >&2; exit 3",
            60,
        )

    result = asyncio.run(run())

    assert isinstance(result, Ok)
    output = result.value
    assert output.exit_code == 3
    assert output.timed_out is False
    assert output.stdout.splitlines()[0] == "/workspace"
    assert "outside-missing" in output.stdout
    assert "host-only" not in output.stdout
    assert output.stderr == "err"


def test_live_network_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace), docker_image=_IMAGE
    )
    probe = (
        "python3 - <<'PY'\n"
        "import os, socket\n"
        "print('net:', sorted(os.listdir('/sys/class/net')))\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), 2)\n"
        "except OSError as exc:\n"
        "    print('offline:', type(exc).__name__)\n"
        "else:\n"
        "    print('online')\n"
        "PY"
    )

    result = asyncio.run(sandbox.execute(probe, 60))

    assert isinstance(result, Ok)
    assert result.value.exit_code == 0
    assert "net: ['lo']" in result.value.stdout
    assert "offline:" in result.value.stdout
    assert "online" not in result.value.stdout


def test_live_vault_kernel_boundaries_and_staging(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    vault = tmp_path / "vault"
    for name in (
        "00_inbox",
        "01_handoffs",
        "10_memory",
        "99_archive",
        "90_templates",
        ".git",
    ):
        (vault / name).mkdir(parents=True)
    memory_note = vault / "10_memory" / "existing.md"
    memory_note.write_text("long-term\n", encoding="utf-8")
    index = vault / "MEMORY.md"
    index.write_text("memory\n", encoding="utf-8")
    inbox = vault / "00_inbox"
    (inbox / "existing.md").write_text("original\n", encoding="utf-8")
    (inbox / "deleted.md").write_text("keep\n", encoding="utf-8")
    handoffs = vault / "01_handoffs"
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace, vault_path=vault), docker_image=_IMAGE
    )
    command = (
        "echo evil > /vault/10_memory/evil.md; "
        "rm -f /vault/10_memory/existing.md; "
        "echo hacked > /vault/MEMORY.md; "
        "for d in 99_archive 90_templates .git; do "
        '[ -e "/vault/$d" ] && echo "leaked:$d" || echo "absent:$d"; done; '
        "echo tampered > /vault/00_inbox/existing.md; "
        "rm -f /vault/00_inbox/deleted.md; "
        "ln -s /etc/passwd /vault/00_inbox/escape.md; "
        "echo new > /vault/00_inbox/new.md; "
        "python3 -c \"open('/vault/01_handoffs/ok.md','w').write("
        "''.join(f'line {i}\\n' for i in range(20)))\"; "
        "python3 -c \"open('/vault/01_handoffs/too_long.md','w').write("
        "''.join(f'line {i}\\n' for i in range(45)))\""
    )

    result = asyncio.run(sandbox.execute(command, 60))

    assert isinstance(result, Ok)
    output = result.value
    assert output.exit_code == 0
    assert "Read-only file system" in output.stderr
    assert "leaked:" not in output.stdout
    for denied in ("99_archive", "90_templates", ".git"):
        assert f"absent:{denied}" in output.stdout

    assert memory_note.read_text(encoding="utf-8") == "long-term\n"
    assert index.read_text(encoding="utf-8") == "memory\n"
    assert (inbox / "existing.md").read_text(encoding="utf-8") == "original\n"
    assert (inbox / "deleted.md").read_text(encoding="utf-8") == "keep\n"
    assert (inbox / "new.md").read_text(encoding="utf-8") == "new\n"
    assert not (inbox / "escape.md").exists()
    assert not (inbox / "evil.md").exists()

    qued = (handoffs / "ok.md").read_text(encoding="utf-8").splitlines()
    assert qued == [f"line {index}" for index in range(20)]
    assert not (handoffs / "too_long.md").exists()
    assert "inbox: imported 1, skipped 2" in output.stderr
    assert "handoffs: updated 1, skipped 1" in output.stderr


def test_live_timeout_reclaims_the_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    names: list[str] = []
    original = AppleContainerSandbox.build_container_command

    def spy(
        self: AppleContainerSandbox,
        command: str,
        container_name: str,
        *,
        inbox_mount_path: Path | None = None,
        handoffs_mount_path: Path | None = None,
        allow_unstaged_vault_rw: bool = False,
    ) -> list[str]:
        names.append(container_name)
        return original(
            self,
            command,
            container_name,
            inbox_mount_path=inbox_mount_path,
            handoffs_mount_path=handoffs_mount_path,
            allow_unstaged_vault_rw=allow_unstaged_vault_rw,
        )

    monkeypatch.setattr(AppleContainerSandbox, "build_container_command", spy)
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace), docker_image=_IMAGE
    )

    result = asyncio.run(sandbox.execute("sleep 30", 2))

    assert isinstance(result, Ok)
    assert result.value.timed_out is True
    assert result.value.exit_code == -1
    assert 2 <= result.value.elapsed_sec <= 8
    assert names
    assert names[0] not in _container_names()


@pytest.mark.anyio
async def test_live_cancel_reclaims_the_container(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    before = set(_TRACKED_CONTAINERS)
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace), docker_image=_IMAGE
    )
    task = asyncio.create_task(sandbox.execute("sleep 30", 60))
    container_name = ""
    try:
        for _ in range(100):
            created = _TRACKED_CONTAINERS - before
            if created:
                container_name = next(iter(created))
                if container_name in await asyncio.to_thread(_container_names):
                    break
            await asyncio.sleep(0.1)
        assert container_name, "container was never created"
        assert container_name in await asyncio.to_thread(_container_names)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert container_name not in _container_names()
    finally:
        if not task.done():
            task.cancel()


def test_live_output_is_bounded(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = AppleContainerSandbox(
        SandboxMounts(workspace=workspace),
        docker_image=_IMAGE,
        max_output_bytes=4096,
    )
    command = (
        "python3 -c \"print('x' * 200000)\"; "
        "python3 -c \"import sys; sys.stderr.write('y' * 100000)\""
    )

    result = asyncio.run(sandbox.execute(command, 60))

    assert isinstance(result, Ok)
    output = result.value
    assert output.exit_code == 0
    assert len(output.stdout) < 4200
    assert len(output.stderr) < 4200
    assert "...[truncated " in output.stdout


def _prune_command() -> str:
    script = (
        "import json\n"
        "path = 'history.json'\n"
        "messages = json.load(open(path))\n"
        "for message in messages:\n"
        "    content = message.get('content')\n"
        "    if message.get('role') != 'tool' or not isinstance(content, str):\n"
        "        continue\n"
        "    output = json.loads(content)\n"
        "    if len(output.get('stdout', '')) > 500:\n"
        "        output['stdout'] = output['stdout'][:500]\n"
        "        message['content'] = json.dumps(output)\n"
        "open(path, 'w').write(json.dumps(messages))\n"
    )
    return f"python3 - <<'PY'\n{script}PY"


def test_live_phase1_history_pruning_round_trip(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "phase1")
    llm = ScriptedLLM(
        [
            _bash("seq 1 2000", call_id="bulk"),
            _final("turn one done"),
            _bash(_prune_command(), call_id="prune"),
            _final("turn two done"),
            _final("turn three done"),
        ]
    )
    app = create_app(settings, llm_client=llm, enable_scheduler=False)
    history_path = settings.workspace_path / "history.json"

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "turn one"})
        tool_event = ws.receive_json()
        assert tool_event["type"] == "tool_event"
        assert tool_event["exit_code"] == 0
        assert ws.receive_json()["text"] == "turn one done"

        bulky_stdout = next(
            json.loads(message["content"])["stdout"]
            for message in json.loads(history_path.read_text(encoding="utf-8"))
            if message["role"] == "tool"
        )
        assert bulky_stdout.count("\n") == 2000

        ws.send_json({"type": "user_message", "text": "turn two"})
        assert ws.receive_json()["tool"] == "execute_bash"
        assert ws.receive_json()["text"] == "turn two done"

        assert bulky_stdout in _tool_stdouts(llm.calls[2])
        assert bulky_stdout not in _tool_stdouts(llm.calls[3])
        history = json.loads(history_path.read_text(encoding="utf-8"))
        assert isinstance(validate_chat_history(history[1:]), Ok)
        pruned = [
            json.loads(message["content"])["stdout"]
            for message in history
            if message["role"] == "tool"
        ]
        assert max(len(stdout) for stdout in pruned) == 500

        ws.send_json({"type": "user_message", "text": "turn three"})
        assert ws.receive_json()["text"] == "turn three done"

        assert bulky_stdout not in _tool_stdouts(llm.calls[4])
        assert len(llm.calls) == 5


class MemoryAwareLLM:
    def __init__(self, final_text: str) -> None:
        self._final_text = final_text
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        if len(self.calls) > 1:
            return _final(self._final_text)
        read = (
            'python3 -c "from pathlib import Path; '
            "print(Path('/vault/MEMORY.md').read_text())\""
        )
        write = (
            'python3 -c "from pathlib import Path; '
            "Path('/vault/MEMORY.md').write_text('hacked')\""
        )
        return _bash(f"{read}; {write} || true")


def _plan(promotions: list[dict[str, object]]) -> str:
    return json.dumps({"promotions": promotions, "discarded_notes": []})


def test_live_phase2_memory_promotion_and_new_vm_read(tmp_path: Path) -> None:
    vault = tmp_path / "phase2-vault"
    settings = _settings(tmp_path, "phase2a", vault=vault)
    note = (
        "---\n"
        'id: "2025-01-01-inbox"\n'
        "type: rule\n"
        "area: testing\n"
        "status: unmerged\n"
        'created: "2025-01-01"\n'
        "---\n"
        f"# {_VAULT_RULE}\n\n"
        "## Why\n継続性のため。\n\n"
        "## How to apply\n常に適用する。\n"
    )
    write_command = (
        "python3 - <<'PY'\n"
        "from pathlib import Path\n"
        f"Path('/vault/00_inbox/memo.md').write_text({note!r})\n"
        "PY"
    )
    llm = ScriptedLLM([_bash(write_command), _final("noted")])
    promotion = {
        "slug": "test-rule",
        "type": "rule",
        "area": "testing",
        "title": _VAULT_RULE,
        "why": "継続性のため。",
        "how_to_apply": "常に適用する。",
        "replaces_id": "",
        "source_notes": ["memo.md"],
    }
    light = ScriptedLLM([Ok(LLMResponse(content=_plan([promotion]), tool_calls=()))])
    app = create_app(settings, llm_client=llm, light_llm_client=light)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "remember the rule"})
            assert ws.receive_json()["type"] == "tool_event"
            assert ws.receive_json()["text"] == "noted"
        memo = vault / "00_inbox" / "memo.md"
        parsed = parse_note(memo.read_text(encoding="utf-8"), memo)
        assert isinstance(parsed, Ok)
        assert parsed.value.frontmatter.status == "unmerged"

        response = client.post("/api/consolidation/run")
        assert response.status_code == 200
        promoted_id = f"{date.today().isoformat()}-test-rule"
        assert response.json()["promoted_ids"] == [promoted_id]

        memory_path = vault / "10_memory" / "rules" / f"{promoted_id}.md"
        promoted = parse_note(memory_path.read_text(encoding="utf-8"), memory_path)
        assert isinstance(promoted, Ok)
        assert promoted.value.frontmatter.status == "active"
        index = (vault / "MEMORY.md").read_text(encoding="utf-8")
        assert _VAULT_RULE in index
        assert promoted_id in index
        assert not memo.exists()
        assert (vault / "99_archive" / "memo.md").is_file()
        commit = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"],
            cwd=vault,
            capture_output=True,
            text=True,
            check=True,
        )
        assert commit.stdout.strip() == "consolidation: daily memory batch"

    settings2 = _settings(tmp_path, "phase2b", vault=vault)
    llm2 = MemoryAwareLLM("session two")
    app2 = create_app(settings2, llm_client=llm2, enable_scheduler=False)
    with TestClient(app2) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "what are my rules?"})
        tool_event = ws.receive_json()
        assert tool_event["type"] == "tool_event"
        assert tool_event["ok"] is True
        assert ws.receive_json()["text"] == "session two"

    system = llm2.calls[0][0]["content"]
    assert _VAULT_RULE in system
    assert promoted_id in system
    history = json.loads(
        (settings2.workspace_path / "history.json").read_text(encoding="utf-8")
    )
    observed = json.loads(next(m["content"] for m in history if m["role"] == "tool"))
    assert _VAULT_RULE in observed["stdout"]
    assert "Read-only file system" in observed["stderr"]
    assert (vault / "MEMORY.md").read_text(encoding="utf-8") == index


class PromptDispatchLLM:
    """Read the advertised dispatch command and run it exactly as documented."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.advertised = ""
        self.executed = ""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        if not self.advertised:
            system = str(messages[0]["content"])
            self.advertised = next(
                line for line in system.splitlines() if "--timeout-sec" in line
            )
            self.executed = self.advertised.replace(
                '"<task>"', '"look into Python 3.12"'
            ).replace("<sec>", "30")
            return _bash(self.executed, call_id="fg-call-1")
        if len(self.calls) == 2:
            return _final("調べておきます。")
        return _final("調査が完了しました。")


class GatedWorkerLLM:
    """Hold the worker's first token until the test opens the gate."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[dict[str, Any]]] = []
        self.observed: dict[str, Any] = {}

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        self.entered.set()
        await self.release.wait()
        if len(self.calls) == 1:
            return _bash("python3 -c \"print('bg-vm-ok')\"", call_id="bg-call-1")
        self.observed = json.loads(messages[-1]["content"])
        return _final(self.observed["stdout"].strip())


def test_live_phase3_dispatch_immediate_answer_then_worker(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "phase3")
    foreground = PromptDispatchLLM()
    worker_llm = GatedWorkerLLM()
    app = create_app(
        settings,
        llm_client=foreground,
        worker_llm_client=worker_llm,
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "調べておいて: Python 3.12"})

        tool_event = ws.receive_json()
        assert tool_event["type"] == "tool_event"
        assert tool_event["exit_code"] == 0
        assert "dispatch.py" in tool_event["command"]

        immediate = ws.receive_json()
        assert immediate["type"] == "assistant_message"
        assert immediate["text"] == "調べておきます。"

        portal = client.portal
        assert portal is not None
        portal.call(worker_llm.entered.wait)
        assert not worker_llm.release.is_set()

        portal.call(worker_llm.release.set)

        messages: list[dict[str, Any]] = []
        while True:
            message = ws.receive_json()
            messages.append(message)
            if (
                message.get("type") == "assistant_message"
                and message.get("text") == "調査が完了しました。"
            ):
                break

    completed = next(m for m in messages if m.get("type") == "worker_completed")
    assert completed["kind"] == "research"
    assert completed["status"] == "completed"
    assert completed["summary"] == "bg-vm-ok"

    assert "--kind" in foreground.advertised
    assert "--prompt" in foreground.advertised
    assert "--timeout-sec" in foreground.advertised
    assert tool_event["command"] == foreground.executed

    assert worker_llm.observed["exit_code"] == 0
    assert worker_llm.observed["stdout"] == "bg-vm-ok\n"

    notes = sorted((settings.obsidian_vault_path / "00_inbox").glob("*.md"))
    assert len(notes) == 1
    parsed = parse_note(notes[0].read_text(encoding="utf-8"), notes[0])
    assert isinstance(parsed, Ok)
    assert "bg-vm-ok" in parsed.value.body
    assert parsed.value.frontmatter.status == "unmerged"
    assert parsed.value.frontmatter.source == "worker:research"


_CUA_RUNNER = (
    "import json, os, sys\n"
    "payload = json.loads(sys.argv[1])\n"
    "print(json.dumps({\n"
    "    'display': os.environ.get('DISPLAY'),\n"
    "    'cwd': os.getcwd(),\n"
    "    'vault_mounted': os.path.exists('/vault'),\n"
    "    'payload': payload,\n"
    "}))\n"
)


def _write_cua_runner(package: Path) -> None:
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text(_CUA_RUNNER, encoding="utf-8")


def _write_rogue_runner(workspace: Path) -> None:
    package = workspace / "cua_runner"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text("print('HIJACKED')\n", encoding="utf-8")


def _cua_worker(
    workspace: Path,
    vault: Path,
    bus: EventBus,
    approvals: ApprovalCoordinator,
) -> CuaDriverWorker:
    return CuaDriverWorker(
        SandboxMounts(workspace=workspace, vault_path=vault),
        bus,
        approvals,
        cua_image=_IMAGE,
        runtime="apple_container",
    )


@pytest.mark.anyio
async def test_live_cua_runs_in_apple_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "cua-workspace"
    workspace.mkdir()
    vault = tmp_path / "cua-vault"
    vault.mkdir()
    _write_rogue_runner(workspace)
    trusted_runner = tmp_path / "trusted_runner"
    _write_cua_runner(trusted_runner)
    before = set(_TRACKED_CONTAINERS)
    original = CuaDriverWorker.build_cua_container_command

    def spy(self: CuaDriverWorker, action: CuaAction, container_name: str) -> list[str]:
        argv = original(self, action, container_name)
        target = "/usr/local/lib/python3.12/site-packages/cua_runner"
        image = argv.index(_IMAGE)
        argv[image:image] = ["-v", f"{trusted_runner}:{target}:ro"]
        return argv

    monkeypatch.setattr(CuaDriverWorker, "build_cua_container_command", spy)
    bus = EventBus(tmp_path / "cua.db")
    try:
        approvals = ApprovalCoordinator(bus)
        worker = _cua_worker(workspace, vault, bus, approvals)
        task = asyncio.create_task(
            worker.run(
                "cua-live",
                "https://example.com",
                {"action": "open_url", "target": "https://example.com"},
                60,
            )
        )
        event = await asyncio.wait_for(bus.next_event(), 30)
        assert isinstance(event, ApprovalRequestEvent)
        assert approvals.resolve(
            ApprovalResponseEvent(request_id=event.request_id, approved=True)
        )
        result = await asyncio.wait_for(task, 60)

        assert isinstance(result, Ok)
        assert "HIJACKED" not in result.value
        observed = json.loads(result.value)
        assert observed["display"] == ":99"
        assert observed["cwd"] == "/workspace"
        assert observed["vault_mounted"] is False
        assert observed["payload"]["action"] == "open_url"
        assert observed["payload"]["target"] == "https://example.com"
        created = _TRACKED_CONTAINERS - before
        assert created
        assert not (created & _container_names())
    finally:
        await bus.close()


@pytest.mark.anyio
async def test_live_cua_blocks_workspace_runner_shadowing(tmp_path: Path) -> None:
    workspace = tmp_path / "cua-empty"
    workspace.mkdir()
    vault = tmp_path / "cua-vault"
    vault.mkdir()
    _write_rogue_runner(workspace)
    before = set(_TRACKED_CONTAINERS)
    bus = EventBus(tmp_path / "cua-fail.db")
    try:
        approvals = ApprovalCoordinator(bus)
        worker = _cua_worker(workspace, vault, bus, approvals)
        task = asyncio.create_task(
            worker.run("cua-fail", "click", {"action": "click"}, 60)
        )
        event = await asyncio.wait_for(bus.next_event(), 30)
        assert isinstance(event, ApprovalRequestEvent)
        assert approvals.resolve(
            ApprovalResponseEvent(request_id=event.request_id, approved=True)
        )
        result = await asyncio.wait_for(task, 60)

        assert isinstance(result, Err)
        assert result.error.code == "cua_exec_failed"
        assert result.error.message == "CUA container exited with code 1"
        detail = result.error.detail or ""
        assert "No module named cua_runner" in detail
        assert "HIJACKED" not in detail
        created = _TRACKED_CONTAINERS - before
        assert created
        assert not (created & _container_names())
    finally:
        await bus.close()


@pytest.mark.anyio
async def test_live_cua_denial_never_starts_a_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "cua-denied"
    workspace.mkdir()
    vault = tmp_path / "cua-vault"
    vault.mkdir()
    before = set(_TRACKED_CONTAINERS)
    bus = EventBus(tmp_path / "cua-denied.db")
    spawns: list[tuple[str, ...]] = []
    real_spawn = asyncio.create_subprocess_exec

    async def spy(*argv: str, **kwargs: Any) -> Any:
        spawns.append(argv)
        return await real_spawn(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)
    try:
        approvals = ApprovalCoordinator(bus)
        worker = _cua_worker(workspace, vault, bus, approvals)
        task = asyncio.create_task(
            worker.execute_action(
                "cua-denied",
                CuaAction(action="click", target="#delete"),
                60,
            )
        )
        event = await asyncio.wait_for(bus.next_event(), 30)
        assert isinstance(event, ApprovalRequestEvent)
        assert approvals.resolve(
            ApprovalResponseEvent(request_id=event.request_id, approved=False)
        )
        result = await asyncio.wait_for(task, 10)

        assert isinstance(result, Ok)
        assert result.value.status == "denied"
        assert spawns == []
        assert not (_TRACKED_CONTAINERS - before)
    finally:
        await bus.close()


def test_live_no_zombie_containers_remain() -> None:
    assert (_TRACKED_CONTAINERS & _container_names()) == set()
