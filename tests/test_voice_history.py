"""Voice turns share history.json with text turns: one lock, whole pairs only."""

import asyncio
import base64
import json
import threading
from array import array
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.harness import HistoryStore, validate_chat_history
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.voice import (
    AvatarController,
    CascadeVoicePipeline,
    ChatClientVoiceLLM,
    EnergyVAD,
    TTSAudio,
    VoiceProviderRegistry,
)


class RecordingChatLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(self.reply, ())


class ToolFirstChatLLM(RecordingChatLLM):
    """Text turn that parks inside Bash so a voice turn can barge in."""

    def __init__(self) -> None:
        super().__init__("text reply")

    async def chat(self, messages, tools=None, response_format=None, model=None) -> LLMResponse:
        self.calls.append(messages)
        if len(self.calls) == 1:
            call = ToolCall(id="call-1", name="execute_bash", arguments={"command": "sleep 120", "timeout_sec": 120})
            return LLMResponse("", (call,))
        return LLMResponse(self.reply, ())


class SlowCleanupSandbox:
    """Bash whose cancellation teardown is still running when voice reads history."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.cleanup_done = threading.Event()

    async def execute(self, command: str, timeout_sec: int = 120) -> Any:
        self.started.set()
        try:
            await asyncio.sleep(120)
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)
            self.cleanup_done.set()
            raise


class FakeSTT:
    def __init__(self, text: str = "voice line", probe: Callable[[], bool] | None = None) -> None:
        self.text = text
        self.probe = probe
        self.probes: list[bool] = []

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        if self.probe is not None:
            self.probes.append(self.probe())
        return self.text


class GatedSTT:
    """Holds the voice turn inside the history lock until the test opens the gate."""

    def __init__(self, text: str = "voice line") -> None:
        self.text = text
        self.entered = threading.Event()
        self.release = threading.Event()

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        self.entered.set()
        await asyncio.get_running_loop().run_in_executor(None, self.release.wait)
        return self.text


class FakeTTS:
    async def synthesize(self, text: str) -> TTSAudio:
        return TTSAudio(array("h", [12000] * 240).tobytes(), sample_rate=24000, audio_format="pcm16")


def _pcm_base64(samples: int = 1600) -> str:
    return base64.b64encode(array("h", [2000] * samples).tobytes()).decode()


def _make_client(
    tmp_path: Path,
    *,
    chat_llm: RecordingChatLLM,
    voice_llm: RecordingChatLLM,
    stt: Any,
    sandbox: Any = None,
) -> TestClient:
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
    )
    vad = EnergyVAD()
    tts = FakeTTS()
    registry = VoiceProviderRegistry()
    registry.register_llm("local", ChatClientVoiceLLM(voice_llm))
    registry.register_tts("local", tts)
    registry.register_stt("local", stt)
    registry.register_vad("local", vad)
    pipeline = CascadeVoicePipeline(vad=vad, stt=stt, llm=registry.get_llm("local"), tts=tts)
    bash: Any = SlowCleanupSandbox() if sandbox is None else sandbox
    app = create_app(
        settings,
        llm=chat_llm,
        bash_sandbox=bash,
        voice_registry=registry,
        voice_pipeline=pipeline,
        avatar_controller=AvatarController("vrm"),
    )
    return TestClient(app)


def _receive_until(ws, kind: str, limit: int = 120) -> dict[str, Any]:
    for _ in range(limit):
        message = ws.receive_json()
        if message["type"] == kind:
            return message
    raise AssertionError(f"did not receive {kind}")


def _receive_replies(ws, texts: set[str], limit: int = 120) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect assistant replies by text; a reply may land before the other turn's frames."""
    replies: dict[str, Any] = {}
    seen: list[dict[str, Any]] = []
    for _ in range(limit):
        message = ws.receive_json()
        seen.append(message)
        if message["type"] == "assistant_message":
            replies[message["text"]] = message
            if texts <= replies.keys():
                return replies, seen
    raise AssertionError(f"did not receive {texts}: {[message['type'] for message in seen]}")


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path) -> Iterator[Path]:
    (tmp_path / "workspace").mkdir(parents=True, exist_ok=True)
    yield tmp_path / "workspace"


def test_voice_turn_waits_for_text_tool_cleanup(tmp_path: Path) -> None:
    sandbox = SlowCleanupSandbox()
    stt = FakeSTT("voice line", probe=sandbox.cleanup_done.is_set)
    voice_llm = RecordingChatLLM("voice reply")
    chat_llm = ToolFirstChatLLM()
    client = _make_client(tmp_path, chat_llm=chat_llm, voice_llm=voice_llm, stt=stt, sandbox=sandbox)

    with client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "user_message", "text": "typed line"})
        assert sandbox.started.wait(10), "the text turn never reached Bash"
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        _receive_until(ws, "voice_audio_out")

    # The voice turn read history only after the cancelled tool call was settled.
    assert stt.probes == [True]
    history = json.loads((tmp_path / "workspace" / "history.json").read_text(encoding="utf-8"))
    validate_chat_history(history)
    assert history[-2:] == [
        {"role": "user", "content": "voice line"},
        {"role": "assistant", "content": "voice reply"},
    ]
    tool_results = [message for message in history if message.get("role") == "tool"]
    assert len(tool_results) == 1
    assert tool_results[0]["tool_call_id"] == "call-1"
    assert "interrupted" in tool_results[0]["content"]
    # The cancelled text turn never produced a reply that could overwrite the voice turn.
    assert not any(message.get("content") == "text reply" for message in history)
    assert len(chat_llm.calls) == 1


def test_text_turn_waits_for_voice_history(tmp_path: Path) -> None:
    stt = GatedSTT()
    voice_llm = RecordingChatLLM("voice reply")
    chat_llm = RecordingChatLLM("text reply")
    client = _make_client(tmp_path, chat_llm=chat_llm, voice_llm=voice_llm, stt=stt)

    with client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        assert stt.entered.wait(10), "the voice turn never started"
        ws.send_json({"type": "user_message", "text": "typed line"})
        stt.release.set()
        replies, seen = _receive_replies(ws, {"voice reply", "text reply"})
        if not any(message["type"] == "voice_audio_out" for message in seen):
            _receive_until(ws, "voice_audio_out")

    assert replies["voice reply"]["source"] == "voice"
    # The queued text turn only ran once the voice turn had saved its exchange.
    assert chat_llm.calls, "the text turn never reached the LLM"
    sent = chat_llm.calls[0]
    assert {"role": "user", "content": "voice line"} in sent
    assert {"role": "assistant", "content": "voice reply"} in sent
    history = json.loads((tmp_path / "workspace" / "history.json").read_text(encoding="utf-8"))
    validate_chat_history(history)
    assert history == [
        {"role": "user", "content": "voice line"},
        {"role": "assistant", "content": "voice reply"},
        {"role": "user", "content": "typed line"},
        {"role": "assistant", "content": "text reply"},
    ]


def test_voice_preserves_external_edits_during_transcription(tmp_path: Path) -> None:
    stt = GatedSTT()
    client = _make_client(tmp_path, chat_llm=RecordingChatLLM("text"), voice_llm=RecordingChatLLM("reply"), stt=stt)
    store = HistoryStore(tmp_path / "workspace" / "history.json")
    with client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        assert stt.entered.wait(10)
        store.path.write_text("{broken", encoding="utf-8")
        stt.release.set()
        assert _receive_until(ws, "error")["code"] == "history_corrupted"
    assert store.path.read_text(encoding="utf-8") == "{broken"


_DANGLING_GROUP = json.dumps(
    [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "execute_bash", "arguments": "{}"}}
            ],
        }
    ]
)


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ('{"role": "user"', "history_corrupted"),
        (_DANGLING_GROUP, "history_invalid_pairs"),
    ],
)
def test_voice_turn_refuses_broken_history(tmp_path: Path, payload: str, expected_code: str) -> None:
    history_path = tmp_path / "workspace" / "history.json"
    backup_path = HistoryStore(history_path).backup_path
    history_path.write_text(payload, encoding="utf-8")
    backup_path.write_text(payload, encoding="utf-8")
    before = history_path.read_bytes(), backup_path.read_bytes()

    voice_llm = RecordingChatLLM("voice reply")
    client = _make_client(tmp_path, chat_llm=RecordingChatLLM("text reply"), voice_llm=voice_llm, stt=FakeSTT())

    with client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        error = _receive_until(ws, "error")

    assert error["code"] == expected_code
    # A broken history never reaches the LLM and is never rewritten, backup included.
    assert voice_llm.calls == []
    assert (history_path.read_bytes(), backup_path.read_bytes()) == before
