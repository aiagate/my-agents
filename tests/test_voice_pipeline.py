"""Voice provider, VAD, registry and cascaded pipeline tests."""

import asyncio
import base64
import json
from array import array
from typing import Any

import httpx
import pytest

from my_agents.config import Settings
from my_agents.llm import LLMResponse
from my_agents.voice import (
    CascadeVoicePipeline,
    ChatClientVoiceLLM,
    EnergyVAD,
    HttpJsonTTS,
    OpenAICompatibleSTT,
    OpenAICompatibleTTS,
    TTSAudio,
    VoiceProviderRegistry,
)

pytestmark = pytest.mark.anyio


def _pcm(amplitude: int, samples: int = 320) -> bytes:
    return array("h", [amplitude] * samples).tobytes()


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# --- VAD --------------------------------------------------------------------


def test_energy_vad_threshold_and_hangover() -> None:
    vad = EnergyVAD(threshold_rms=100.0, hangover_chunks=2)
    assert vad.threshold_rms == 100.0
    assert vad.hangover_chunks == 2

    assert vad.is_speech(_pcm(1000)) is True
    # Two silent chunks are tolerated, the third closes the utterance.
    assert vad.is_speech(_pcm(0)) is True
    assert vad.is_speech(_pcm(0)) is True
    assert vad.is_speech(_pcm(0)) is False
    assert vad.is_speech(_pcm(0)) is False


def test_energy_vad_ignores_silence_before_speech() -> None:
    vad = EnergyVAD(threshold_rms=100.0)
    assert vad.is_speech(_pcm(0)) is False
    assert vad.is_speech(b"") is False


def test_energy_vad_from_settings() -> None:
    settings = Settings(voice_vad_threshold_rms=42.0, voice_vad_hangover_chunks=5)
    vad = EnergyVAD.from_settings(settings)
    assert (vad.threshold_rms, vad.hangover_chunks) == (42.0, 5)


# --- STT / TTS --------------------------------------------------------------


async def test_stt_transcribes_and_strips() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "  hello world  "})

    settings = Settings(llm_base_url="https://api.test/v1", llm_api_key="k", voice_stt_model="whisper")
    async with _client(handler) as http:
        stt = OpenAICompatibleSTT(settings, http_client=http)
        assert await stt.transcribe(_pcm(1000), 16000) == "hello world"

    request = seen[0]
    assert request.url.path == "/v1/audio/transcriptions"
    assert request.headers["authorization"] == "Bearer k"
    assert b'name="model"' in request.content and b"whisper" in request.content


async def test_stt_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="stt down")

    async with _client(handler) as http:
        stt = OpenAICompatibleSTT(
            base_url="https://api.test/v1", model="whisper", http_client=http
        )
        with pytest.raises(RuntimeError, match="stt down"):
            await stt.transcribe(_pcm(1000))

    with pytest.raises(ValueError):
        await OpenAICompatibleSTT(base_url="", model="m").transcribe(_pcm(1000))
    with pytest.raises(ValueError):
        await OpenAICompatibleSTT(base_url="https://api.test", model="").transcribe(_pcm(1000))
    with pytest.raises(ValueError):
        await OpenAICompatibleSTT(base_url="https://api.test", model="m").transcribe(b"")


async def test_tts_synthesizes_audio() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"PCMDATA")

    settings = Settings(
        llm_base_url="https://api.test/v1",
        llm_api_key="k",
        voice_tts_model="tts",
        voice_tts_voice="alloy",
    )
    async with _client(handler) as http:
        tts = OpenAICompatibleTTS(settings, http_client=http)
        audio = await tts.synthesize("hi there")

    assert audio == TTSAudio(b"PCMDATA", audio_format="pcm")
    payload = json.loads(seen[0].content)
    assert (payload["model"], payload["voice"], payload["input"]) == ("tts", "alloy", "hi there")
    assert seen[0].headers["authorization"] == "Bearer k"


async def test_json_tts_decodes_base64_audio() -> None:
    audio = base64.b64encode(b"WAVDATA").decode()

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"speaker": 1, "text": "hi"}
        return httpx.Response(
            200, json={"audio": audio, "format": "wav"}, headers={"content-type": "application/json"}
        )

    async with _client(handler) as http:
        tts = HttpJsonTTS(
            "https://tts.test/synth", text_field="text", template={"speaker": 1}, http_client=http
        )
        assert await tts.synthesize("hi") == TTSAudio(b"WAVDATA", audio_format="wav")


async def test_json_tts_rejects_bad_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"audio": "not base64!"}, headers={"content-type": "application/json"})

    async with _client(handler) as http:
        tts = HttpJsonTTS("https://tts.test/synth", http_client=http)
        with pytest.raises(ValueError):
            await tts.synthesize("hi")


async def test_json_tts_uses_content_type_for_audio_bytes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"mp3bytes", headers={"content-type": "audio/mpeg"})

    async with _client(handler) as http:
        tts = HttpJsonTTS("https://tts.test/synth", http_client=http)
        assert await tts.synthesize("hi") == TTSAudio(b"mp3bytes", audio_format="mp3")


# --- ChatClientVoiceLLM / registry -----------------------------------------


class _FakeLLM:
    def __init__(self, content: str = "reply") -> None:
        self.content = content
        self.calls: list[tuple[list[dict[str, Any]], str | None]] = []

    async def chat(self, messages, tools=None, response_format=None, model=None):
        self.calls.append((messages, model))
        return LLMResponse(self.content, ())


async def test_chat_client_voice_llm_builds_messages() -> None:
    llm = _FakeLLM("hello back")
    adapter = ChatClientVoiceLLM(llm, model="small", system_prompt="be brief")
    reply = await adapter.generate("hello", [{"role": "assistant", "content": "earlier"}])

    assert reply == "hello back"
    messages, model = llm.calls[0]
    assert model == "small"
    assert messages == [
        {"role": "system", "content": "be brief"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": "hello"},
    ]


def test_registry_lookup_and_unknown_provider() -> None:
    registry = VoiceProviderRegistry()
    vad, stt, llm, tts = EnergyVAD(), _FakeSTT("x"), _FakeLLM("y"), _FakeTTS(b"z")
    registry.register_vad("local", vad)
    registry.register_stt("local", stt)
    registry.register_llm("local", llm)
    registry.register_tts("local", tts)

    assert registry.get_vad("local") is vad
    assert registry.get_stt("local") is stt
    assert registry.get_llm("local") is llm
    assert registry.get_tts("local") is tts
    assert (registry.list_llms(), registry.list_tts(), registry.list_stt(), registry.list_vad()) == (
        ["local"],
        ["local"],
        ["local"],
        ["local"],
    )
    with pytest.raises(KeyError, match="not registered"):
        registry.get_tts("missing")


# --- pipeline ---------------------------------------------------------------


class _AlwaysSpeechVAD:
    def is_speech(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bool:
        return bool(pcm_bytes)


class _FakeSTT:
    def __init__(self, text: str, delay: float = 0.0) -> None:
        self.text = text
        self.delay = delay
        self.received = 0

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        self.received = len(audio_bytes)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.text


class _FakeTTS:
    def __init__(self, audio: bytes = b"audio") -> None:
        self.audio = audio
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> TTSAudio:
        self.texts.append(text)
        return TTSAudio(self.audio, audio_format="pcm16")


class _FakeVoiceLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(self, user_text: str, history=None) -> str:
        self.prompts.append(user_text)
        return self.reply


def _pipeline(stt: _FakeSTT, llm: _FakeVoiceLLM, tts: _FakeTTS) -> CascadeVoicePipeline:
    return CascadeVoicePipeline(vad=_AlwaysSpeechVAD(), stt=stt, llm=llm, tts=tts)


async def test_pipeline_runs_full_cascade() -> None:
    stt, llm, tts = _FakeSTT("what time is it"), _FakeVoiceLLM("noon"), _FakeTTS(b"voice")
    pipeline = _pipeline(stt, llm, tts)
    result = await pipeline.process_utterance(_pcm(1000))

    assert result.transcript == "what time is it"
    assert result.reply_text == "noon"
    assert result.audio.audio_bytes == b"voice"
    assert result.cancelled is False


async def test_pipeline_keeps_large_utterances() -> None:
    pipeline = _pipeline(_FakeSTT("big"), _FakeVoiceLLM("ok"), _FakeTTS())
    chunk = _pcm(1000, samples=100_000)  # 200 KB of speech per chunk
    for _ in range(5):
        assert pipeline.feed_chunk(chunk) is None
    utterance = pipeline.feed_chunk(b"")  # silence closes the utterance
    assert utterance is not None
    assert len(utterance) == len(chunk) * 5


async def test_pipeline_rejects_empty_transcript() -> None:
    pipeline = _pipeline(_FakeSTT("   "), _FakeVoiceLLM("ok"), _FakeTTS())
    with pytest.raises(ValueError, match="empty transcript"):
        await pipeline.process_utterance(_pcm(1000))


async def test_pipeline_cancel_current_aborts_in_flight_turn() -> None:
    stt = _FakeSTT("slow", delay=5.0)
    pipeline = _pipeline(stt, _FakeVoiceLLM("ok"), _FakeTTS())
    turn = asyncio.create_task(pipeline.process_utterance(_pcm(1000)))
    await asyncio.sleep(0.05)
    pipeline.cancel_current()
    with pytest.raises(asyncio.CancelledError):
        await turn


async def test_pipeline_cancel_clears_buffer_and_swaps_providers() -> None:
    tts_a, tts_b = _FakeTTS(b"a"), _FakeTTS(b"b")
    pipeline = _pipeline(_FakeSTT("text"), _FakeVoiceLLM("reply"), tts_a)
    pipeline.feed_chunk(_pcm(1000))
    pipeline.cancel_current()
    assert pipeline.feed_chunk(b"") is None

    pipeline.set_tts(tts_b)
    assert (await pipeline.process_utterance(_pcm(1000))).audio.audio_bytes == b"b"
