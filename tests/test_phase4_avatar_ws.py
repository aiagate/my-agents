"""Phase 4 Definition of Done: voice + avatar over the single /ws socket."""

import asyncio
import base64
import json
import math
import re
import shutil
import struct
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import BashOutput, LocalDevSandbox, SandboxMounts
from my_agents.voice import (
    CascadeVoicePipeline,
    EnergyVAD,
    STTProvider,
    TTSAudio,
    TTSProvider,
    VoiceLLMProvider,
    VoiceProviderRegistry,
    VoiceTurnResult,
)

_SAMPLE_RATE = 16000


def _pcm(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _utterance() -> bytes:
    return _pcm([1200] * 160)


def _sine_pcm16(
    frequency: float,
    amplitude: float,
    *,
    sample_rate: int = 24000,
    count: int = 2400,
) -> bytes:
    return b"".join(
        struct.pack(
            "<h",
            int(
                amplitude * 32767 * math.sin(2 * math.pi * frequency * i / sample_rate)
            ),
        )
        for i in range(count)
    )


@dataclass
class _FakeSTT:
    text: str = "こんにちは"
    calls: list[tuple[bytes, int]] = field(default_factory=list)

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = _SAMPLE_RATE
    ) -> Result[str, AppError]:
        self.calls.append((audio_bytes, sample_rate))
        return Ok(self.text)


@dataclass
class _FakeLLM:
    reply: str
    calls: list[str] = field(default_factory=list)

    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> Result[str, AppError]:
        self.calls.append(user_text)
        return Ok(self.reply)


@dataclass
class _FakeTTS:
    audio: TTSAudio
    calls: list[str] = field(default_factory=list)

    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]:
        self.calls.append(text)
        return Ok(self.audio)


@dataclass
class _ScriptedChatLLM:
    responses: list[Result[LLMResponse, AppError]]
    calls: list[list[dict[str, Any]]] = field(default_factory=list)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        self.calls.append(messages)
        return self.responses.pop(0)


def _final_response(text: str) -> Ok[LLMResponse]:
    return Ok(LLMResponse(content=text, tool_calls=()))


def _bash_response(command: str) -> Ok[LLMResponse]:
    return Ok(
        LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id="call-1",
                    name="execute_bash",
                    arguments={"command": command, "timeout_sec": 30},
                ),
            ),
        )
    )


class _GatedSTT:
    """Block transcription until the test releases it."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[bytes] = []

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = _SAMPLE_RATE
    ) -> Result[str, AppError]:
        self.calls.append(audio_bytes)
        self.started.set()
        await self.release.wait()
        return Ok(self.text)


class _BlockingSTT:
    """Block only when ``block`` is set, and report each blocked call."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.block = True
        self.calls = 0
        self.entered: asyncio.Queue[int] = asyncio.Queue()
        self.release = asyncio.Event()

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = _SAMPLE_RATE
    ) -> Result[str, AppError]:
        self.calls += 1
        if self.block:
            self.entered.put_nowait(self.calls)
            await self.release.wait()
        return Ok(self.text)


class _GatedLLM:
    """Hold the turn until cancelled, to exercise barge-in."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> Result[str, AppError]:
        self.started.set()
        await self.release.wait()
        return Ok("late reply")


class _UnusedLLM:
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[LLMResponse, AppError]:
        return Err(AppError("unused", "foreground LLM must not be called"))


class _BridgePipeline(CascadeVoicePipeline):
    """Fake STT/TTS while the session bridge LLM stays the real one under test."""

    def __init__(self, stt: STTProvider, tts: TTSProvider) -> None:
        super().__init__(vad=EnergyVAD(), stt=stt, llm=_FakeLLM("unused"), tts=tts)
        self._bridge_stt = stt
        self._bridge_tts = tts

    async def process_utterance(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        history: list[dict[str, Any]] | None = None,
        stt: STTProvider | None = None,
        llm: VoiceLLMProvider | None = None,
        tts: TTSProvider | None = None,
    ) -> Result[VoiceTurnResult, AppError]:
        return await super().process_utterance(
            pcm_bytes,
            sample_rate=sample_rate,
            history=history,
            stt=self._bridge_stt,
            llm=llm,
            tts=self._bridge_tts,
        )


class _GatedBashSandbox:
    """Block execute_bash until cancelled, to interrupt a tool mid-flight."""

    def __init__(self, workspace: Path, vault: Path) -> None:
        self._workspace = workspace
        self._vault = vault
        self.entered = asyncio.Event()

    @property
    def agent_workspace_path(self) -> Path:
        return self._workspace

    @property
    def agent_vault_path(self) -> Path:
        return self._vault

    @property
    def dispatch_command(self) -> str:
        return ""

    async def execute(
        self, command: str, timeout_sec: int
    ) -> Result[BashOutput, AppError]:
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _RejectingVAD:
    def is_speech(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bool:
        return False


def _app(
    tmp_path: Path,
    registry: VoiceProviderRegistry,
    name: str,
    *,
    llm_client: Any = None,
) -> Any:
    settings = Settings(
        workspace_path=tmp_path / f"{name}-workspace",
        db_path=tmp_path / f"{name}.db",
        obsidian_vault_path=tmp_path / f"{name}-vault",
        max_context_tokens=1000,
        max_bash_timeout_sec=60,
    )
    return create_app(
        settings,
        llm_client=llm_client or _UnusedLLM(),
        sandbox=LocalDevSandbox(
            SandboxMounts(settings.workspace_path, settings.obsidian_vault_path)
        ),
        voice_registry=registry,
        enable_scheduler=False,
    )


def _registry(
    *,
    llm_a: Any = None,
    llm_b: Any = None,
    tts_a: TTSAudio | None = None,
    tts_b: TTSAudio | None = None,
) -> VoiceProviderRegistry:
    registry = VoiceProviderRegistry()
    registry.register_llm("llm_a", llm_a or _FakeLLM("alpha reply"))
    if llm_b is not None:
        registry.register_llm("llm_b", llm_b)
    registry.register_tts(
        "tts_a",
        _FakeTTS(
            tts_a
            or TTSAudio(
                _sine_pcm16(220.0, 0.6),
                sample_rate=24000,
            )
        ),
    )
    if tts_b is not None:
        registry.register_tts("tts_b", _FakeTTS(tts_b))
    registry.register_stt("stt", _FakeSTT())
    registry.register_vad("energy", EnergyVAD())
    return registry


def _receive_until(
    ws: Any,
    predicate: Callable[[list[dict[str, Any]]], bool],
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for _ in range(limit):
        message = ws.receive_json()
        messages.append(message)
        if predicate(messages):
            return messages
    raise AssertionError(f"condition not met after {limit} messages: {messages}")


def _voice_turn(ws: Any) -> list[dict[str, Any]]:
    ws.send_json(
        {
            "type": "voice_audio",
            "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
            "sample_rate": _SAMPLE_RATE,
            "end_of_speech": True,
        }
    )
    return _receive_until(
        ws,
        lambda messages: (
            messages[-1].get("type") == "avatar_frame"
            and messages[-1].get("speaking") is False
            and messages[-1].get("expression") == "idle"
        ),
    )


def _frames(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [message for message in messages if message.get("type") == "avatar_frame"]


def test_phase4_dod_voice_turn_swaps_llm_tts_and_avatar(tmp_path: Path) -> None:
    tts_a_audio = TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000)
    tts_b_audio = TTSAudio(_sine_pcm16(660.0, 0.95), sample_rate=24000)
    llm_a = _FakeLLM("alpha reply")
    llm_b = _FakeLLM("beta reply")
    app = _app(
        tmp_path,
        _registry(llm_a=llm_a, llm_b=llm_b, tts_a=tts_a_audio, tts_b=tts_b_audio),
        "phase4-dod",
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        first = _voice_turn(ws)
        frames = _frames(first)
        assert frames[0]["expression"] == "thinking"
        assert frames[0]["format"] == "live2d"
        transcript = next(m for m in first if m.get("type") == "voice_transcript")
        assert transcript["text"] == "こんにちは"
        assistant = next(m for m in first if m.get("type") == "assistant_message")
        assert assistant["text"] == "alpha reply"
        assert assistant["source"] == "voice"
        assert assistant["llm"] == "llm_a"
        assert assistant["tts"] == "tts_a"
        audio_out = next(m for m in first if m.get("type") == "voice_audio_out")
        assert audio_out["tts"] == "tts_a"
        assert audio_out["turn_seq"] == 1
        assert base64.b64decode(audio_out["audio_b64"]) == tts_a_audio.audio_bytes
        assert all(frame.get("turn_seq") == 1 for frame in frames)
        assert frames[-1]["format"] == "live2d"
        assert frames[-1]["speaking"] is False
        assert frames[-1]["expression"] == "idle"
        assert any(
            frame.get("params", {}).get("ParamMouthOpenY", 0.0) > 0.3
            for frame in frames
        )

        ws.send_json(
            {
                "type": "voice_config",
                "avatar_format": "vrm",
                "llm_provider": "llm_b",
                "tts_provider": "tts_b",
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "voice_config_ack"
        assert ack["avatar_format"] == "vrm"
        assert ack["llm_provider"] == "llm_b"
        assert ack["tts_provider"] == "tts_b"
        assert ack["available"]["llm"] == ["llm_a", "llm_b"]
        assert ack["available"]["tts"] == ["tts_a", "tts_b"]
        reset = ws.receive_json()
        assert reset["type"] == "avatar_frame"
        assert reset["format"] == "vrm"

        second = _voice_turn(ws)
        frames = _frames(second)
        assistant = next(m for m in second if m.get("type") == "assistant_message")
        assert assistant["text"] == "beta reply"
        assert assistant["llm"] == "llm_b"
        assert assistant["tts"] == "tts_b"
        audio_out = next(m for m in second if m.get("type") == "voice_audio_out")
        assert audio_out["tts"] == "tts_b"
        assert audio_out["turn_seq"] == 2
        assert base64.b64decode(audio_out["audio_b64"]) == tts_b_audio.audio_bytes
        assert all(frame.get("turn_seq") == 2 for frame in frames)
        assert frames[-1]["format"] == "vrm"
        assert frames[-1]["speaking"] is False
        assert frames[-1]["expression"] == "idle"
        assert any(
            frame.get("blendShapes", {}).get("aa", 0.0) > 0.0 for frame in frames
        )

    assert app.state.active_voice_providers["llm"] == "llm_b"
    assert app.state.active_voice_providers["tts"] == "tts_b"
    assert llm_a.calls == ["こんにちは"]
    assert llm_b.calls == ["こんにちは"]


def test_voice_and_text_turns_share_one_session_history(tmp_path: Path) -> None:
    stt = _FakeSTT("私の名前は葵です")
    session_llm = _ScriptedChatLLM(
        [
            _bash_response("printf 'voice-tool-ok'"),
            _final_response("葵さんですね、覚えました。"),
            _final_response("葵さんです。"),
            _final_response("音声とテキストは同じ履歴です。"),
        ]
    )
    settings = Settings(
        workspace_path=tmp_path / "phase4-session-workspace",
        db_path=tmp_path / "phase4-session.db",
        obsidian_vault_path=tmp_path / "phase4-session-vault",
        max_context_tokens=1000,
        max_bash_timeout_sec=60,
    )
    app = create_app(
        settings,
        llm_client=session_llm,
        sandbox=LocalDevSandbox(
            SandboxMounts(settings.workspace_path, settings.obsidian_vault_path)
        ),
        voice_pipeline=_BridgePipeline(
            stt, _FakeTTS(TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000))
        ),
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        first = _voice_turn(ws)
        assert any(
            message.get("type") == "tool_event"
            and "voice-tool-ok" in message.get("command", "")
            for message in first
        )
        first_assistant = next(
            message for message in first if message.get("type") == "assistant_message"
        )
        assert first_assistant["text"] == "葵さんですね、覚えました。"

        stt.text = "私の名前は？"
        second = _voice_turn(ws)
        second_assistant = next(
            message for message in second if message.get("type") == "assistant_message"
        )
        assert second_assistant["text"] == "葵さんです。"

        second_history = json.dumps(session_llm.calls[2], ensure_ascii=False)
        assert "私の名前は葵です" in second_history
        assert "葵さんですね、覚えました。" in second_history

        ws.send_json({"type": "user_message", "text": "ここまでの話を要約して"})
        text_messages = _receive_until(
            ws,
            lambda received: any(
                message.get("type") == "assistant_message"
                and message.get("source") != "voice"
                for message in received
            ),
        )
        text_assistant = next(
            message
            for message in text_messages
            if message.get("type") == "assistant_message"
            and message.get("source") != "voice"
        )
        assert text_assistant["text"] == "音声とテキストは同じ履歴です。"

        text_history = json.dumps(session_llm.calls[3], ensure_ascii=False)
        assert "私の名前は葵です" in text_history
        assert "葵さんです。" in text_history
        assert "私の名前は？" in text_history

    history_path = settings.workspace_path / "history.json"
    saved = json.dumps(
        json.loads(history_path.read_text(encoding="utf-8")), ensure_ascii=False
    )
    assert "私の名前は葵です" in saved
    assert "葵さんです。" in saved


def test_injected_registry_default_llm_is_called_not_the_session_default(
    tmp_path: Path,
) -> None:
    injected = _FakeLLM("injected reply")
    registry = VoiceProviderRegistry()
    registry.register_llm("default", injected)
    registry.register_tts(
        "default", _FakeTTS(TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000))
    )
    registry.register_stt("default", _FakeSTT())
    registry.register_vad("default", EnergyVAD())
    app = _app(tmp_path, registry, "phase4-injected-default")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        messages = _voice_turn(ws)

    assistant = next(m for m in messages if m.get("type") == "assistant_message")
    assert assistant["text"] == "injected reply"
    assert assistant["llm"] == "default"
    assert injected.calls == ["こんにちは"]


def test_cancelled_tool_voice_turn_keeps_the_next_text_turn_healthy(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "phase4-cancel-workspace"
    vault = tmp_path / "phase4-cancel-vault"
    session_llm = _ScriptedChatLLM(
        [_bash_response("sleep 30"), _final_response("復旧しました")]
    )
    sandbox = _GatedBashSandbox(workspace, vault)
    settings = Settings(
        workspace_path=workspace,
        db_path=tmp_path / "phase4-cancel.db",
        obsidian_vault_path=vault,
        max_context_tokens=1000,
        max_bash_timeout_sec=60,
    )
    app = create_app(
        settings,
        llm_client=session_llm,
        sandbox=sandbox,
        voice_pipeline=_BridgePipeline(
            _FakeSTT("実行して"),
            _FakeTTS(TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000)),
        ),
        enable_scheduler=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        assert ws.receive_json()["expression"] == "thinking"
        portal = client.portal
        assert portal is not None
        portal.call(sandbox.entered.wait)

        ws.send_json({"type": "voice_cancel"})
        _receive_until(
            ws,
            lambda received: any(m.get("type") == "voice_cancelled" for m in received),
            limit=20,
        )

        ws.send_json({"type": "user_message", "text": "続けて"})
        text_messages = _receive_until(
            ws,
            lambda received: any(
                m.get("type") == "assistant_message" and m.get("source") != "voice"
                for m in received
            ),
        )

    assert not any(m.get("type") == "error" for m in text_messages)
    assistant = next(
        m
        for m in text_messages
        if m.get("type") == "assistant_message" and m.get("source") != "voice"
    )
    assert assistant["text"] == "復旧しました"
    history = json.loads((workspace / "history.json").read_text(encoding="utf-8"))
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"] == "復旧しました"


def test_rejecting_vad_returns_voice_no_speech_without_running_the_pipeline(
    tmp_path: Path,
) -> None:
    stt = _FakeSTT()
    llm = _FakeLLM("must not answer")
    tts = _FakeTTS(TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000))
    registry = VoiceProviderRegistry()
    registry.register_llm("llm_a", llm)
    registry.register_tts("tts_a", tts)
    registry.register_stt("stt", stt)
    registry.register_vad("energy", EnergyVAD())
    registry.register_vad("reject", _RejectingVAD())
    app = _app(tmp_path, registry, "phase4-vad")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_config", "vad_provider": "reject"})
        ack = ws.receive_json()
        assert ack["type"] == "voice_config_ack"
        assert ack["vad_provider"] == "reject"
        assert ws.receive_json()["expression"] == "idle"

        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        messages = _receive_until(
            ws,
            lambda received: any(
                m.get("type") == "error" and m.get("code") == "voice_no_speech"
                for m in received
            ),
        )

    assert any(
        m.get("type") == "error" and m.get("code") == "voice_no_speech"
        for m in messages
    )
    assert any(
        m.get("type") == "avatar_frame" and m.get("expression") == "idle"
        for m in messages
    )
    assert not {
        "voice_transcript",
        "assistant_message",
        "voice_audio_out",
    } & {m.get("type") for m in messages}
    assert stt.calls == []
    assert llm.calls == []
    assert tts.calls == []


def test_voice_config_is_atomic_when_one_provider_is_missing(
    tmp_path: Path,
) -> None:
    llm_a = _FakeLLM("alpha reply")
    llm_b = _FakeLLM("beta reply")
    app = _app(
        tmp_path,
        _registry(llm_a=llm_a, llm_b=llm_b),
        "phase4-atomic",
    )

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_config",
                "llm_provider": "llm_b",
                "tts_provider": "missing",
            }
        )
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["code"] == "provider_not_found"
        assert app.state.active_voice_providers["llm"] == "llm_a"
        assert app.state.active_voice_providers["tts"] == "tts_a"

        messages = _voice_turn(ws)
        assistant = next(m for m in messages if m.get("type") == "assistant_message")
        assert assistant["text"] == "alpha reply"
        assert assistant["llm"] == "llm_a"

    assert llm_b.calls == []


def test_turn_keeps_its_provider_snapshot_after_a_config_swap(tmp_path: Path) -> None:
    stt = _GatedSTT("最初の発話")
    llm_a = _FakeLLM("alpha reply")
    llm_b = _FakeLLM("beta reply")
    tts_a_audio = TTSAudio(_sine_pcm16(220.0, 0.6), sample_rate=24000)
    tts_b_audio = TTSAudio(_sine_pcm16(660.0, 0.95), sample_rate=24000)
    registry = VoiceProviderRegistry()
    registry.register_llm("llm_a", llm_a)
    registry.register_llm("llm_b", llm_b)
    registry.register_tts("tts_a", _FakeTTS(tts_a_audio))
    registry.register_tts("tts_b", _FakeTTS(tts_b_audio))
    registry.register_stt("stt", stt)
    registry.register_vad("energy", EnergyVAD())
    app = _app(tmp_path, registry, "phase4-snapshot")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        thinking = ws.receive_json()
        assert thinking["expression"] == "thinking"
        assert thinking["format"] == "live2d"
        portal = client.portal
        assert portal is not None
        portal.call(stt.started.wait)

        ws.send_json(
            {
                "type": "voice_config",
                "avatar_format": "vrm",
                "llm_provider": "llm_b",
                "tts_provider": "tts_b",
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "voice_config_ack"
        reset = ws.receive_json()
        assert reset["type"] == "avatar_frame"
        assert reset["expression"] == "idle"
        assert reset["format"] == "vrm"

        portal.call(stt.release.set)
        first = _receive_until(
            ws,
            lambda received: (
                received[-1].get("type") == "avatar_frame"
                and received[-1].get("speaking") is False
                and received[-1].get("expression") == "idle"
            ),
        )
        first_assistant = next(
            message for message in first if message.get("type") == "assistant_message"
        )
        assert first_assistant["text"] == "alpha reply"
        assert first_assistant["llm"] == "llm_a"
        assert first_assistant["tts"] == "tts_a"
        first_audio = next(
            message for message in first if message.get("type") == "voice_audio_out"
        )
        assert first_audio["tts"] == "tts_a"
        assert first_audio["audio_b64"] == base64.b64encode(
            tts_a_audio.audio_bytes
        ).decode("ascii")
        assert {frame["format"] for frame in _frames(first)} == {"live2d"}

        stt.text = "二番目の発話"
        second = _voice_turn(ws)
        second_assistant = next(
            message for message in second if message.get("type") == "assistant_message"
        )
        assert second_assistant["text"] == "beta reply"
        assert second_assistant["llm"] == "llm_b"
        assert second_assistant["tts"] == "tts_b"
        second_audio = next(
            message for message in second if message.get("type") == "voice_audio_out"
        )
        assert second_audio["tts"] == "tts_b"
        assert {frame["format"] for frame in _frames(second)} == {"vrm"}

    assert llm_a.calls == ["最初の発話"]
    assert llm_b.calls == ["二番目の発話"]


def test_voice_cancel_barges_in_without_blocking_the_socket(tmp_path: Path) -> None:
    gated = _GatedLLM()
    app = _app(tmp_path, _registry(llm_a=gated), "phase4-barge-in")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        thinking = ws.receive_json()
        assert thinking["type"] == "avatar_frame"
        assert thinking["expression"] == "thinking"
        portal = client.portal
        assert portal is not None
        portal.call(gated.started.wait)

        ws.send_json({"type": "voice_cancel"})
        messages = _receive_until(
            ws,
            lambda received: (
                any(m.get("type") == "voice_cancelled" for m in received)
                and any(
                    m.get("type") == "avatar_frame"
                    and m.get("speaking") is False
                    and m.get("expression") == "idle"
                    for m in received
                )
            ),
            limit=10,
        )

    assert not any(m.get("type") == "assistant_message" for m in messages)
    cancelled = next(m for m in messages if m.get("type") == "voice_cancelled")
    assert cancelled["turn_seq"] == 2


def _streaming_registry(stt: Any) -> VoiceProviderRegistry:
    registry = VoiceProviderRegistry()
    registry.register_llm("llm_a", _FakeLLM("alpha reply"))
    registry.register_tts("tts_a", _FakeTTS(TTSAudio(_sine_pcm16(220.0, 0.6))))
    registry.register_stt("stt", stt)
    registry.register_vad("energy", EnergyVAD())
    return registry


def test_interrupt_discards_stale_idle_and_shutdown_drains_tasks(
    tmp_path: Path,
) -> None:
    stt = _BlockingSTT("最初の発話")
    app = _app(tmp_path, _streaming_registry(stt), "phase4-interrupt")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        thinking = ws.receive_json()
        assert thinking["expression"] == "thinking"
        portal = client.portal
        assert portal is not None
        assert portal.call(stt.entered.get) == 1

        stt.block = False
        stt.text = "二番目の発話"
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        second = _receive_until(
            ws,
            lambda received: (
                received[-1].get("type") == "avatar_frame"
                and received[-1].get("speaking") is False
                and received[-1].get("expression") == "idle"
            ),
        )
        frames = _frames(second)
        assert frames[0]["expression"] == "thinking"
        assert frames[-1]["expression"] == "idle"
        assert all(frame["expression"] != "idle" for frame in frames[1:-1])

        stt.block = True
        stt.text = "三番目の発話"
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(_utterance()).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        assert portal.call(stt.entered.get) == 3
        assert any(not task.done() for task in app.state.voice_tasks)

    assert app.state.voice_tasks == set()


def test_split_chunks_are_concatenated_before_stt(tmp_path: Path) -> None:
    stt = _FakeSTT()
    app = _app(tmp_path, _streaming_registry(stt), "phase4-streaming")
    first = _utterance()
    second = _pcm([1200] * 80)
    tail = _utterance()

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        for chunk in (first, second):
            ws.send_json(
                {
                    "type": "voice_audio",
                    "audio_b64": base64.b64encode(chunk).decode("ascii"),
                    "sample_rate": _SAMPLE_RATE,
                    "end_of_speech": False,
                }
            )
        assert ws.receive_json()["buffered_bytes"] == len(first)
        assert ws.receive_json()["buffered_bytes"] == len(first) + len(second)

        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(tail).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        messages = _receive_until(
            ws,
            lambda received: (
                received[-1].get("type") == "avatar_frame"
                and received[-1].get("speaking") is False
                and received[-1].get("expression") == "idle"
            ),
        )

    assistant = next(m for m in messages if m.get("type") == "assistant_message")
    assert assistant["text"] == "alpha reply"
    assert stt.calls == [(first + second + tail, _SAMPLE_RATE)]


def test_cancelled_chunks_do_not_leak_into_the_next_turn(tmp_path: Path) -> None:
    stt = _FakeSTT("次の発話")
    app = _app(tmp_path, _streaming_registry(stt), "phase4-cancel-buffer")
    stale = _utterance()
    fresh = _pcm([900] * 64)

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(stale).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": False,
            }
        )
        assert ws.receive_json()["buffered"] is True

        ws.send_json({"type": "voice_cancel"})
        cancelled = _receive_until(
            ws,
            lambda received: any(m.get("type") == "voice_cancelled" for m in received),
        )
        assert any(m.get("type") == "avatar_frame" for m in cancelled)

        ws.send_json(
            {
                "type": "voice_audio",
                "audio_b64": base64.b64encode(fresh).decode("ascii"),
                "sample_rate": _SAMPLE_RATE,
                "end_of_speech": True,
            }
        )
        _receive_until(
            ws,
            lambda received: (
                received[-1].get("type") == "avatar_frame"
                and received[-1].get("speaking") is False
                and received[-1].get("expression") == "idle"
            ),
        )

    assert stt.calls == [(fresh, _SAMPLE_RATE)]


def test_voice_audio_validation_keeps_the_connection_alive(tmp_path: Path) -> None:
    app = _app(tmp_path, _registry(), "phase4-validation")
    encoded = base64.b64encode(_utterance()).decode("ascii")

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        too_much_pcm = base64.b64encode(b"\x00" * 4_194_305).decode("ascii")
        invalid_payloads = [
            {"type": "voice_audio", "audio_b64": "A" * 6_000_001},
            {"type": "voice_audio", "audio_b64": too_much_pcm},
            {"type": "voice_audio", "audio_b64": "not base64!!"},
            {"type": "voice_audio", "audio_b64": encoded, "sample_rate": True},
            {"type": "voice_audio", "audio_b64": encoded, "sample_rate": 0},
            {"type": "voice_audio", "audio_b64": encoded, "sample_rate": 999999},
        ]
        for payload in invalid_payloads:
            ws.send_json(payload)
            error = ws.receive_json()
            assert error["type"] == "error"
            assert error["code"] == "invalid_payload"

        ws.send_json({"type": "voice_cancel"})
        idle = ws.receive_json()
        assert idle["type"] == "avatar_frame"
        assert idle["expression"] == "idle"
        cancelled = ws.receive_json()
        assert cancelled["type"] == "voice_cancelled"


def test_voice_providers_api_and_avatar_ui_smoke(tmp_path: Path) -> None:
    app = _app(tmp_path, _registry(), "phase4-smoke")

    with TestClient(app) as client:
        providers = client.get("/api/voice/providers")
        assert providers.status_code == 200
        data = providers.json()
        assert data["avatar_format"] == "live2d"
        assert data["llm_provider"] == "llm_a"
        assert data["tts_provider"] == "tts_a"
        assert set(data["available"]) == {"llm", "tts", "stt", "vad"}
        assert data["available"]["llm"] == ["llm_a"]
        assert data["available"]["tts"] == ["tts_a"]

        page = client.get("/")
        assert page.status_code == 200
        assert "avatarCanvas" in page.text
        assert "myAgentsAvatarBridge" in page.text
        assert "/api/voice/providers" in page.text
        for token in (
            "stopVoicePlayback",
            "captureToken",
            "timestamp_ms",
            "registerRenderer",
            "mouth_open",
            "suppressPlayback",
            "activeTurnSeq",
            "minAllowedTurnSeq",
            "queuedAvatarFrames",
            "turn_seq",
            "playbackStartMs",
            "ctx.resume",
        ):
            assert token in page.text

        script = re.search(r"<script>(.*)</script>", page.text, re.S)
        assert script is not None
        # A late thinking frame must not lift the suppression that a barge-in set.
        control_block = re.search(
            r"const isControl = .*?applyAvatarFrame\(frame\);\n    return;\n  \}",
            script.group(1),
            re.S,
        )
        assert control_block is not None
        assert "suppressPlayback = false" not in control_block.group(0)
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed")
        script_path = tmp_path / "index.js"
        script_path.write_text(script.group(1), encoding="utf-8")
        checked = subprocess.run(
            [node, "--check", str(script_path)], capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stderr
