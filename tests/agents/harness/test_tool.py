"""Tests for execution tools including view_media boundary enforcement."""

import asyncio
import json
from pathlib import Path

import pytest
from models import ScriptedModel, call, reply
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent, FunctionToolResultEvent, ModelRequest, ToolReturn
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.ui.ag_ui import AGUIAdapter
from pydantic_ai.usage import RunUsage

from my_agents.agents.harness.tool import execution_tools
from my_agents.execution import BashResult

_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
_PDF = b"%PDF-1.4\n%dummy\n"


class _Sandbox:
    def __init__(self, agent_workspace: Path, agent_vault: Path | None = None) -> None:
        self.agent_workspace_path = agent_workspace
        self.agent_vault_path = agent_vault

    async def execute(self, command: str, timeout_sec: int) -> BashResult:
        return BashResult("", "", 0, False, 1)


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


async def _call_view_media(toolset, *, path: str, timeout_sec: int):
    ctx = _ctx()
    tool = (await toolset.get_tools(ctx))["view_media"]
    return await toolset.call_tool("view_media", {"path": path, "timeout_sec": timeout_sec}, ctx, tool)


@pytest.mark.anyio
async def test_view_media_schema_requires_path_and_timeout(tmp_path: Path) -> None:
    toolset = execution_tools(_Sandbox(Path("/workspace")), host_workspace_path=tmp_path)
    tool_def = (await toolset.get_tools(_ctx()))["view_media"].tool_def

    schema = tool_def.parameters_json_schema
    assert schema["required"] == ["path", "timeout_sec"]
    assert schema["properties"]["timeout_sec"]["type"] == "integer"
    assert schema["properties"]["timeout_sec"]["exclusiveMinimum"] == 0
    assert "default" not in schema["properties"]["timeout_sec"]


@pytest.mark.anyio
async def test_view_media_reads_workspace_and_vault_images_and_audio(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    vault = tmp_path / "vault"
    (ws / "attachments").mkdir(parents=True)
    (vault / "raw").mkdir(parents=True)
    (ws / "attachments" / "flyer.png").write_bytes(_PNG)
    (vault / "raw" / "memo.wav").write_bytes(_WAV)

    toolset = execution_tools(
        _Sandbox(Path("/workspace"), Path("/vault")),
        host_workspace_path=ws,
        host_vault_path=vault,
    )

    img_result = await _call_view_media(toolset, path="/workspace/attachments/flyer.png", timeout_sec=5)
    assert isinstance(img_result, ToolReturn)
    assert img_result.return_value == {
        "path": "/workspace/attachments/flyer.png",
        "media_type": "image/png",
        "bytes": len(_PNG),
    }
    assert isinstance(img_result.content, list) and len(img_result.content) == 1
    assert isinstance(img_result.content[0], BinaryContent)
    assert img_result.content[0].data == _PNG
    assert img_result.content[0].media_type == "image/png"

    # Relative path resolves under workspace.
    rel_result = await _call_view_media(toolset, path="attachments/flyer.png", timeout_sec=5)
    assert isinstance(rel_result, ToolReturn)
    assert rel_result.return_value["path"] == "/workspace/attachments/flyer.png"

    # Mounted vault audio is readable too.
    audio_result = await _call_view_media(toolset, path="/vault/raw/memo.wav", timeout_sec=5)
    assert isinstance(audio_result, ToolReturn)
    assert audio_result.return_value == {
        "path": "/vault/raw/memo.wav",
        "media_type": "audio/wav",
        "bytes": len(_WAV),
    }
    assert isinstance(audio_result.content[0], BinaryContent)
    assert audio_result.content[0].media_type == "audio/wav"


@pytest.mark.anyio
async def test_view_media_enforces_boundaries_symlinks_types_and_size(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    vault = tmp_path / "vault"
    outside = tmp_path / "outside"
    ws.mkdir()
    vault.mkdir()
    outside.mkdir()

    (outside / "secret.png").write_bytes(_PNG)
    (ws / "link.png").symlink_to(outside / "secret.png")
    (ws / "dirlink").symlink_to(outside)
    (ws / "subdir").mkdir()
    (ws / "empty.png").write_bytes(b"")
    (ws / "note.txt").write_text("hello", encoding="utf-8")
    (ws / "flyer.pdf").write_bytes(_PDF)
    (ws / "big.png").write_bytes(_PNG + b"0" * 32)
    (vault / "pic.png").write_bytes(_PNG)

    toolset = execution_tools(
        _Sandbox(Path("/workspace"), None),
        host_workspace_path=ws,
        host_vault_path=vault,
        max_media_bytes=24,
    )

    assert "outside" in (await _call_view_media(toolset, path="/etc/passwd", timeout_sec=5))["error"]
    assert (
        "outside" in (await _call_view_media(toolset, path="/workspace/../outside/secret.png", timeout_sec=5))["error"]
    )
    # Vault is not mounted when agent_vault_path is None.
    assert "outside" in (await _call_view_media(toolset, path="/vault/pic.png", timeout_sec=5))["error"]
    assert "symlink" in (await _call_view_media(toolset, path="/workspace/link.png", timeout_sec=5))["error"]
    assert "symlink" in (await _call_view_media(toolset, path="/workspace/dirlink/secret.png", timeout_sec=5))["error"]
    assert "not a regular file" in (await _call_view_media(toolset, path="/workspace/subdir", timeout_sec=5))["error"]
    assert "empty" in (await _call_view_media(toolset, path="/workspace/empty.png", timeout_sec=5))["error"]
    assert "unsupported" in (await _call_view_media(toolset, path="/workspace/note.txt", timeout_sec=5))["error"]
    assert "pdftoppm" in (await _call_view_media(toolset, path="/workspace/flyer.pdf", timeout_sec=5))["error"]
    assert "exceeds" in (await _call_view_media(toolset, path="/workspace/big.png", timeout_sec=5))["error"]


@pytest.mark.anyio
async def test_view_media_keeps_binary_out_of_persisted_tool_history(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "page1.png").write_bytes(_PNG)
    toolset = execution_tools(_Sandbox(Path("/workspace")), host_workspace_path=ws)

    step = 0
    seen_binary: list[BinaryContent] = []
    dumped_history: list[dict] = []

    async def stream(messages, info):
        nonlocal step
        step += 1
        if step == 1:
            yield {
                0: DeltaToolCall(
                    name="view_media", json_args='{"path":"/workspace/page1.png","timeout_sec":5}', tool_call_id="c1"
                )
            }
        else:
            for part in messages[-1].parts:
                if isinstance(getattr(part, "content", None), list):
                    for item in part.content:
                        if isinstance(item, BinaryContent):
                            seen_binary.append(item)
            yield "198円です"

    async def handler(ctx, events):
        async for ev in events:
            if isinstance(ev, FunctionToolResultEvent):
                for msg in AGUIAdapter.dump_messages([ModelRequest(parts=[ev.part])]):
                    dumped_history.append(msg.model_dump(mode="json", exclude_none=True, exclude={"id"}))

    agent = Agent(FunctionModel(stream_function=stream), toolsets=[toolset])
    result = await agent.run("読んで", event_stream_handler=handler)

    assert result.output == "198円です"
    assert len(seen_binary) == 1 and seen_binary[0].data == _PNG
    assert len(dumped_history) == 1
    assert dumped_history[0]["role"] == "tool"
    assert json.loads(dumped_history[0]["content"]) == {
        "path": "/workspace/page1.png",
        "media_type": "image/png",
        "bytes": len(_PNG),
    }


@pytest.mark.anyio
async def test_view_media_timeout_returns_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "slow.png").write_bytes(_PNG)
    toolset = execution_tools(_Sandbox(Path("/workspace")), host_workspace_path=ws)

    async def fake_wait_for(coro, timeout):
        coro.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)
    res = await _call_view_media(toolset, path="/workspace/slow.png", timeout_sec=1)
    assert "timed out" in res["error"]


@pytest.mark.anyio
async def test_view_media_missing_timeout_triggers_retry(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.png").write_bytes(_PNG)
    llm = ScriptedModel(
        [
            reply("", [call("m1", "view_media", {"path": "/workspace/a.png"})]),
            reply("", [call("m2", "view_media", {"path": "/workspace/a.png", "timeout_sec": 5})]),
            reply("done"),
        ]
    )
    agent = Agent(llm, toolsets=[execution_tools(_Sandbox(Path("/workspace")), host_workspace_path=ws)])
    result = await agent.run("check")
    assert result.output == "done"
