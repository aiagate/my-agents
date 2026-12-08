"""Tests for the swappable voice providers and cascade pipeline."""

import asyncio
import base64
import json
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from my_agents.config import Settings
from my_agents.result import AppError, Err, Ok, Result
from my_agents.voice.pipeline import CascadeVoicePipeline, VoiceTurnResult
from my_agents.voice.providers import (
    ChatClientVoiceLLM,
    EnergyVAD,
    HttpJsonTTS,
    OpenAICompatibleSTT,
    OpenAICompatibleTTS,
    TTSAudio,
    VoiceProviderRegistry,
)

pytestmark = pytest.mark.anyio

_SAMPLE_RATE = 16000


def _pcm(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _loud(samples: int = 320) -> bytes:
    return _pcm([1000] * samples)


def _silent(samples: int = 320) -> bytes:
    return _pcm([0] * samples)


def _ok[T](result: Result[T, AppError]) -> T:
    assert isinstance(result, Ok), result
    return result.value


def _err(result: Result[Any, AppError]) -> AppError:
    assert isinstance(result, Err), result
    return result.error


# --- fakes ---------------------------------------------------------------


@dataclass
class _FakeSTT:
    text: str = "hello"
    error: AppError | None = None
    calls: list[tuple[bytes, int]] = field(default_factory=list)

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = _SAMPLE_RATE
    ) -> Result[str, AppError]:
        self.calls.append((audio_bytes, sample_rate))
        if self.error is not None:
            return Err(self.error)
        return Ok(self.text)


@dataclass
class _FakeLLM:
    reply: str = "hi there"
    error: AppError | None = None
    calls: list[tuple[str, list[dict[str, Any]] | None]] = field(default_factory=list)

    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> Result[str, AppError]:
        self.calls.append((user_text, history))
        if self.error is not None:
            return Err(self.error)
        return Ok(self.reply)


@dataclass
class _FakeTTS:
    audio: bytes = b"pcm-audio"
    error: AppError | None = None
    calls: list[str] = field(default_factory=list)

    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]:
        self.calls.append(text)
        if self.error is not None:
            return Err(self.error)
        return Ok(TTSAudio(self.audio))


class _BlockingTTS:
    """Never finishes until cancelled, to exercise barge-in."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]:
        self.started.set()
        await asyncio.Event().wait()
        return Ok(TTSAudio(b"too late"))


class _SwappingSTT:
    """Swaps the pipeline's providers mid-turn to prove the snapshot wins."""

    def __init__(self, pipeline: CascadeVoicePipeline) -> None:
        self._pipeline = pipeline

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = _SAMPLE_RATE
    ) -> Result[str, AppError]:
        self._pipeline.set_llm(_FakeLLM(reply="swapped"))
        self._pipeline.set_tts(_FakeTTS(audio=b"swapped"))
        return Ok("hello")


def _pipeline(
    *,
    stt: _FakeSTT | None = None,
    llm: _FakeLLM | None = None,
    tts: _FakeTTS | Any = None,
    vad: EnergyVAD | None = None,
    max_utterance_bytes: int = 4 * 1024 * 1024,
) -> CascadeVoicePipeline:
    return CascadeVoicePipeline(
        vad=vad or EnergyVAD(),
        stt=stt or _FakeSTT(),
        llm=llm or _FakeLLM(),
        tts=tts or _FakeTTS(),
        max_utterance_bytes=max_utterance_bytes,
    )


# --- EnergyVAD -----------------------------------------------------------


def test_energy_vad_silence_and_speech() -> None:
    vad = EnergyVAD(threshold_rms=500.0)
    assert vad.is_speech(_silent()) is False
    assert vad.is_speech(_loud()) is True


def test_energy_vad_handles_empty_and_odd_length_bytes() -> None:
    vad = EnergyVAD(threshold_rms=500.0)
    assert vad.is_speech(b"") is False
    assert vad.is_speech(b"\x01") is False
    assert vad.is_speech(_pcm([1000, 1000]) + b"\x01") is True


def test_energy_vad_hangover_keeps_speech_open() -> None:
    vad = EnergyVAD(threshold_rms=500.0, hangover_chunks=2)
    assert vad.is_speech(_loud()) is True
    assert vad.is_speech(_silent()) is True
    assert vad.is_speech(_silent()) is True
    assert vad.is_speech(_silent()) is False

    no_hangover = EnergyVAD(threshold_rms=500.0, hangover_chunks=0)
    assert no_hangover.is_speech(_loud()) is True
    assert no_hangover.is_speech(_silent()) is False


# --- OpenAICompatibleSTT -------------------------------------------------


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "test-key",
        "voice_stt_model": "whisper-1",
        "voice_tts_model": "tts-1",
        "voice_tts_voice": "alloy",
    }
    values.update(overrides)
    return Settings(**values)


async def test_stt_posts_wav_and_returns_transcript() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.test/v1/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert b"RIFF" in request.content
        assert b'name="model"' in request.content
        seen["called"] = True
        return httpx.Response(200, json={"text": "  hello world  "})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        stt = OpenAICompatibleSTT(_settings(), http_client=http)
        result = await stt.transcribe(_loud(160), _SAMPLE_RATE)

    assert seen["called"] is True
    assert _ok(result) == "hello world"


async def test_stt_unconfigured_and_empty_audio_are_errs() -> None:
    async with httpx.AsyncClient() as http:
        stt = OpenAICompatibleSTT(http_client=http)
        assert _err(await stt.transcribe(_loud())).code == "stt_not_configured"

        stt = OpenAICompatibleSTT(
            base_url="https://api.test/v1", model="whisper-1", http_client=http
        )
        assert _err(await stt.transcribe(b"")).code == "stt_empty_audio"


async def test_stt_http_and_json_errors_are_errs() -> None:
    def http_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_error)) as http:
        stt = OpenAICompatibleSTT(
            base_url="https://api.test/v1", model="whisper-1", http_client=http
        )
        error = _err(await stt.transcribe(_loud()))
    assert error.code == "stt_http_error"
    assert "500" in error.message

    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json)) as http:
        stt = OpenAICompatibleSTT(
            base_url="https://api.test/v1", model="whisper-1", http_client=http
        )
        assert _err(await stt.transcribe(_loud())).code == "stt_invalid_json"


# --- OpenAICompatibleTTS -------------------------------------------------


async def test_tts_posts_pcm_request_and_returns_audio() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.test/v1/audio/speech"
        body = json.loads(request.content)
        assert body == {
            "model": "tts-1",
            "voice": "alloy",
            "input": "hello",
            "response_format": "pcm",
        }
        return httpx.Response(200, content=b"pcm-bytes")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = OpenAICompatibleTTS(_settings(), http_client=http)
        result = await tts.synthesize("hello")

    assert result == Ok(TTSAudio(b"pcm-bytes"))


async def test_tts_http_error_and_size_limit() -> None:
    def http_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_error)) as http:
        tts = OpenAICompatibleTTS(_settings(), http_client=http)
        assert _err(await tts.synthesize("hello")).code == "tts_http_error"

    def huge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"0123456789")

    async with httpx.AsyncClient(transport=httpx.MockTransport(huge)) as http:
        tts = OpenAICompatibleTTS(_settings(), http_client=http, max_audio_bytes=4)
        error = _err(await tts.synthesize("hello"))
    assert error.code == "tts_too_large"


def _openai_tts(http: httpx.AsyncClient) -> OpenAICompatibleTTS:
    return OpenAICompatibleTTS(_settings(), http_client=http)


def _json_tts(http: httpx.AsyncClient) -> HttpJsonTTS:
    return HttpJsonTTS("http://voice.test/synthesis", http_client=http)


@pytest.mark.parametrize("build", [_openai_tts, _json_tts], ids=["openai", "json"])
async def test_tts_http_error_does_not_drain_a_huge_streaming_body(
    build: Callable[[httpx.AsyncClient], OpenAICompatibleTTS | HttpJsonTTS],
) -> None:
    consumed = 0

    async def error_body():
        nonlocal consumed
        for _ in range(8):
            consumed += 1
            yield b"e" * (1024 * 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=error_body())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        error = _err(await build(http).synthesize("hello"))

    assert error.code == "tts_http_error"
    assert error.detail == "e" * 500
    assert consumed == 1


async def test_tts_unconfigured_is_err() -> None:
    async with httpx.AsyncClient() as http:
        tts = OpenAICompatibleTTS(http_client=http)
        assert _err(await tts.synthesize("hello")).code == "tts_not_configured"


# --- HttpJsonTTS ---------------------------------------------------------


async def test_http_json_tts_returns_binary_audio() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://voice.test/synthesis"
        assert json.loads(request.content) == {"speaker": 1, "text": "こんにちは"}
        return httpx.Response(
            200, content=b"RIFF-wave", headers={"content-type": "audio/wav"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = HttpJsonTTS(
            "http://voice.test/synthesis", template={"speaker": 1}, http_client=http
        )
        result = await tts.synthesize("こんにちは")

    assert _ok(result) == TTSAudio(b"RIFF-wave", audio_format="wav")


async def test_http_json_tts_decodes_base64_json() -> None:
    encoded = base64.b64encode(b"voicevox-audio").decode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"audio": encoded, "format": "mp3"},
            headers={"content-type": "application/json"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = HttpJsonTTS("http://voice.test/synthesis", http_client=http)
        result = await tts.synthesize("hello")

    assert _ok(result) == TTSAudio(b"voicevox-audio", audio_format="mp3")


async def test_http_json_tts_errors() -> None:
    def http_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_error)) as http:
        tts = HttpJsonTTS("http://voice.test/synthesis", http_client=http)
        assert _err(await tts.synthesize("hello")).code == "tts_http_error"

    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text="not json", headers={"content-type": "application/json"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json)) as http:
        tts = HttpJsonTTS("http://voice.test/synthesis", http_client=http)
        assert _err(await tts.synthesize("hello")).code == "tts_invalid_json"

    def huge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"0123456789")

    async with httpx.AsyncClient(transport=httpx.MockTransport(huge)) as http:
        tts = HttpJsonTTS(
            "http://voice.test/synthesis", http_client=http, max_audio_bytes=4
        )
        assert _err(await tts.synthesize("hello")).code == "tts_too_large"


# --- ChatClientVoiceLLM --------------------------------------------------


@dataclass
class _FakeChatClient:
    content: str = "chat reply"
    model: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Result[Any, AppError]:
        self.messages = messages
        self.model = model
        return Ok(type("_Response", (), {"content": self.content})())


async def test_chat_client_voice_llm_prepends_system_prompt() -> None:
    client = _FakeChatClient(content="answer")
    llm = ChatClientVoiceLLM(client, model="fast", system_prompt="be brief")
    result = await llm.generate("question", [{"role": "user", "content": "earlier"}])

    assert _ok(result) == "answer"
    assert client.model == "fast"
    assert client.messages[0] == {"role": "system", "content": "be brief"}
    assert client.messages[-1] == {"role": "user", "content": "question"}


# --- CascadeVoicePipeline ------------------------------------------------


def test_feed_chunk_returns_utterance_after_hangover() -> None:
    pipeline = _pipeline(vad=EnergyVAD(threshold_rms=500.0, hangover_chunks=1))
    first, second = _loud(160), _loud(160)

    assert pipeline.feed_chunk(_silent()) == Ok(None)
    assert pipeline.feed_chunk(first) == Ok(None)
    assert pipeline.feed_chunk(second) == Ok(None)
    assert pipeline.feed_chunk(_silent()) == Ok(None)
    # Hangover silence is part of the utterance; it is flushed with the speech.
    assert pipeline.feed_chunk(_silent()) == Ok(first + second + _silent())
    assert pipeline.feed_chunk(_silent()) == Ok(None)


def test_feed_chunk_rejects_oversized_utterance() -> None:
    pipeline = _pipeline(max_utterance_bytes=1000)
    assert pipeline.feed_chunk(_loud(320)) == Ok(None)
    error = _err(pipeline.feed_chunk(_loud(320)))
    assert error.code == "utterance_too_large"
    # Buffer was dropped, so silence closes nothing.
    assert pipeline.feed_chunk(_silent()) == Ok(None)


async def test_process_utterance_full_cascade() -> None:
    stt = _FakeSTT(text="  what time is it?  ")
    llm = _FakeLLM(reply="noon")
    tts = _FakeTTS(audio=b"reply-audio")
    pipeline = _pipeline(stt=stt, llm=llm, tts=tts)
    history = [{"role": "user", "content": "earlier"}]

    result = await pipeline.process_utterance(_loud(), history=history)

    assert _ok(result) == VoiceTurnResult(
        transcript="what time is it?",
        reply_text="noon",
        audio=TTSAudio(b"reply-audio"),
    )
    assert stt.calls == [(_loud(), _SAMPLE_RATE)]
    assert llm.calls == [("what time is it?", history)]
    assert tts.calls == ["noon"]


async def test_process_utterance_propagates_stage_errors() -> None:
    stt_error = AppError("stt_failed", "no speech")
    pipeline = _pipeline(stt=_FakeSTT(error=stt_error))
    assert _err(await pipeline.process_utterance(_loud())) == stt_error

    pipeline = _pipeline(stt=_FakeSTT(text="   "))
    assert _err(await pipeline.process_utterance(_loud())).code == "empty_transcript"

    llm_error = AppError("llm_failed", "model down")
    pipeline = _pipeline(llm=_FakeLLM(error=llm_error))
    assert _err(await pipeline.process_utterance(_loud())) == llm_error

    tts_error = AppError("tts_failed", "voice down")
    pipeline = _pipeline(tts=_FakeTTS(error=tts_error))
    assert _err(await pipeline.process_utterance(_loud())) == tts_error


async def test_cancel_current_barge_in() -> None:
    blocking = _BlockingTTS()
    pipeline = _pipeline(tts=blocking)

    turn = asyncio.create_task(pipeline.process_utterance(_loud()))
    await blocking.started.wait()
    pipeline.cancel_current()

    with pytest.raises(asyncio.CancelledError):
        await turn

    pipeline.cancel_current()  # idempotent
    # The pipeline still serves the next turn after a barge-in.
    pipeline.set_tts(_FakeTTS(audio=b"fresh"))
    assert _ok(await pipeline.process_utterance(_loud())).audio.audio_bytes == b"fresh"


def test_reset_buffer_drops_a_partial_utterance() -> None:
    pipeline = _pipeline(vad=EnergyVAD(threshold_rms=500.0, hangover_chunks=0))
    assert pipeline.feed_chunk(_loud(160)) == Ok(None)

    pipeline.reset_buffer()

    # Silence closes nothing, so the old speech fragment cannot leak out.
    assert pipeline.feed_chunk(_silent(160)) == Ok(None)


def test_cancel_current_drops_buffered_audio() -> None:
    pipeline = _pipeline(vad=EnergyVAD(threshold_rms=500.0, hangover_chunks=0))
    assert pipeline.feed_chunk(_loud(160)) == Ok(None)

    pipeline.cancel_current()

    assert pipeline.feed_chunk(_silent(160)) == Ok(None)


async def test_process_utterance_uses_accepted_provider_snapshot() -> None:
    llm = _FakeLLM(reply="accepted")
    tts = _FakeTTS(audio=b"accepted")
    pipeline = _pipeline(llm=llm, tts=tts)
    stt = _SwappingSTT(pipeline)

    result = await pipeline.process_utterance(_loud(), stt=stt, llm=llm, tts=tts)

    assert _ok(result) == VoiceTurnResult(
        transcript="hello", reply_text="accepted", audio=TTSAudio(b"accepted")
    )
    assert tts.calls == ["accepted"]


# --- hot swap through the registry ---------------------------------------


async def test_registry_hot_swaps_llm_and_tts_between_turns() -> None:
    registry = VoiceProviderRegistry()
    registry.register_llm("alpha", _FakeLLM(reply="alpha reply"))
    registry.register_llm("beta", _FakeLLM(reply="beta reply"))
    registry.register_tts("openai", _FakeTTS(audio=b"openai-audio"))
    registry.register_tts("voicevox", _FakeTTS(audio=b"voicevox-audio"))
    registry.register_stt("whisper", _FakeSTT(text="hi"))
    registry.register_vad("energy", EnergyVAD())

    assert registry.list_llms() == ["alpha", "beta"]
    assert registry.list_tts() == ["openai", "voicevox"]
    assert registry.list_stt() == ["whisper"]
    assert registry.list_vad() == ["energy"]

    missing = registry.get_llm("nope")
    assert isinstance(missing, Err)
    assert missing.error.code == "provider_not_found"

    pipeline = CascadeVoicePipeline(
        vad=_ok(registry.get_vad("energy")),
        stt=_ok(registry.get_stt("whisper")),
        llm=_ok(registry.get_llm("alpha")),
        tts=_ok(registry.get_tts("openai")),
    )

    first = _ok(await pipeline.process_utterance(_loud()))
    assert first.reply_text == "alpha reply"
    assert first.audio.audio_bytes == b"openai-audio"

    pipeline.set_llm(_ok(registry.get_llm("beta")))
    pipeline.set_tts(_ok(registry.get_tts("voicevox")))

    second = _ok(await pipeline.process_utterance(_loud()))
    assert second.reply_text == "beta reply"
    assert second.audio.audio_bytes == b"voicevox-audio"
