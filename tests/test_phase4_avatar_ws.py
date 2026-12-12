"""Phase 4 E2E: voice config over HTTP/WS, audio turns and barge-in."""

import asyncio
import base64
from array import array
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.llm import LLMResponse
from my_agents.main import create_app
from my_agents.sandbox import BashSandbox
from my_agents.voice import (
    AvatarController,
    CascadeVoicePipeline,
    ChatClientVoiceLLM,
    EnergyVAD,
    TTSAudio,
    VoiceProviderRegistry,
)


class FakeChatLLM:
    def __init__(self, reply: str = "voice reply") -> None:
        self.reply = reply

    async def chat(self, messages, tools=None, response_format=None, model=None):
        return LLMResponse(self.reply, ())


class FakeSTT:
    def __init__(self, text: str = "hello from voice", delay: float = 0.0) -> None:
        self.text = text
        self.delay = delay

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.text


class FakeTTS:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> TTSAudio:
        self.texts.append(text)
        return TTSAudio(array("h", [12000] * 2400).tobytes(), sample_rate=24000, audio_format="pcm16")


def _pcm_base64(samples: int = 1600) -> str:
    return base64.b64encode(array("h", [2000] * samples).tobytes()).decode()


def _make_client(
    tmp_path: Path, *, stt: FakeSTT | None = None, avatar_format: str = "vrm"
) -> tuple[TestClient, Any]:
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        voice_avatar_format=avatar_format,
    )
    tts = FakeTTS()
    vad = EnergyVAD()
    registry = VoiceProviderRegistry()
    registry.register_llm("local", ChatClientVoiceLLM(FakeChatLLM()))
    registry.register_tts("local", tts)
    registry.register_stt("local", stt or FakeSTT())
    registry.register_vad("local", vad)
    pipeline = CascadeVoicePipeline(
        vad=vad,
        stt=registry.get_stt("local"),
        llm=registry.get_llm("local"),
        tts=tts,
    )
    app = create_app(
        settings,
        llm=FakeChatLLM(),
        bash_sandbox=BashSandbox(settings.workspace_path),
        voice_registry=registry,
        voice_pipeline=pipeline,
        avatar_controller=AvatarController(avatar_format),
    )
    return TestClient(app), app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[tuple[TestClient, Any]]:
    test_client, app = _make_client(tmp_path)
    with test_client:
        yield test_client, app


def _receive_until(ws, kind: str, limit: int = 40) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    for _ in range(limit):
        message = ws.receive_json()
        seen.append(message)
        if message["type"] == kind:
            return message, seen
    raise AssertionError(f"did not receive {kind}: {[m['type'] for m in seen]}")


def test_voice_config_http(client) -> None:
    test_client, _ = client
    config = test_client.get("/api/voice/config")
    assert config.status_code == 200
    payload = config.json()
    assert payload["avatar_format"] == "vrm"
    assert payload["available"] == {
        "llm": ["local"],
        "tts": ["local"],
        "stt": ["local"],
        "vad": ["local"],
    }

    providers = test_client.get("/api/voice/providers")
    assert providers.status_code == 200
    assert providers.json()["llm_provider"] == "local"

    updated = test_client.post("/api/voice/config", json={"avatar_format": "live2d", "llm_provider": "local"})
    assert updated.status_code == 200
    assert updated.json()["avatar_format"] == "live2d"
    assert test_client.get("/api/voice/config").json()["avatar_format"] == "live2d"

    unknown = test_client.post("/api/voice/config", json={"tts_provider": "missing"})
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "unknown_provider"


def test_ws_voice_config_accepts_custom_avatar_format(client) -> None:
    test_client, app = client
    with test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_config", "avatar_format": "custom-rig"})
        ack, _ = _receive_until(ws, "voice_config_ack")
        idle = ws.receive_json()

    assert ack["avatar_format"] == "custom-rig"
    assert app.state.avatar_controller.avatar_format == "custom-rig"
    assert idle["type"] == "avatar_frame"
    assert idle["format"] == "custom-rig"
    assert "params" in idle


def test_ws_voice_turn_emits_transcript_audio_and_avatar(client) -> None:
    test_client, app = client
    with test_client.websocket_connect("/ws") as ws:
        ws.send_json(
            {"type": "voice_audio", "audio_b64": _pcm_base64(), "sample_rate": 16000, "end_of_speech": True}
        )
        transcript, _ = _receive_until(ws, "voice_transcript")
        audio, _ = _receive_until(ws, "voice_audio_out")
        frame, _ = _receive_until(ws, "avatar_frame")

    assert transcript["text"] == "hello from voice"
    assert base64.b64decode(audio["audio_b64"])
    assert audio["audio_format"] == "pcm16"
    assert frame["format"] == "vrm"
    assert "blendShapes" in frame


def test_ws_voice_turn_sends_lipsync_frames(client) -> None:
    test_client, _ = client
    with test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        _, seen = _receive_until(ws, "voice_audio_out")
        frames: list[dict[str, Any]] = []
        for _ in range(40):
            message = ws.receive_json()
            seen.append(message)
            if message["type"] == "avatar_frame":
                frames.append(message)
            if message["type"] == "avatar_frame" and message["expression"] == "idle":
                break

    assert frames
    assert any(frame["speaking"] for frame in frames)
    assert frames[-1]["expression"] == "idle"


def test_ws_voice_cancel_barges_in(tmp_path: Path) -> None:
    test_client, _ = _make_client(tmp_path, stt=FakeSTT("never delivered", delay=5.0))
    with test_client, test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": _pcm_base64(), "end_of_speech": True})
        ws.send_json({"type": "voice_cancel"})
        cancelled, seen = _receive_until(ws, "voice_cancelled")

    assert "turn_seq" in cancelled
    types = [message["type"] for message in seen]
    assert "voice_transcript" not in types
    assert "voice_audio_out" not in types


def test_ws_voice_audio_validation(client) -> None:
    test_client, _ = client
    with test_client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_audio", "audio_b64": ""})
        error = ws.receive_json()
    assert error == {
        "type": "error",
        "code": "invalid_payload",
        "message": "audio_b64 must be a non-empty string",
    }
