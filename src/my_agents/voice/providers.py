"""Swappable voice providers (VAD / STT / LLM / TTS) behind small Protocols."""

import base64
import io
import json
import math
import sys
import wave
from array import array
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from my_agents.config import Settings
from my_agents.llm import LLMClient

type AudioFormat = str

_FORMAT_BY_CONTENT_TYPE: dict[str, str] = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/pcm": "pcm16",
}


@dataclass(frozen=True, slots=True)
class TTSAudio:
    audio_bytes: bytes
    sample_rate: int = 24000
    audio_format: str = "pcm16"


class VADProvider(Protocol):
    def is_speech(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bool: ...


class STTProvider(Protocol):
    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str: ...


class VoiceLLMProvider(Protocol):
    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> str: ...


class TTSProvider(Protocol):
    async def synthesize(self, text: str) -> TTSAudio: ...


def _rms_level(pcm_bytes: bytes) -> float:
    """RMS of 16-bit LE PCM; odd trailing bytes are ignored."""
    usable = len(pcm_bytes) // 2 * 2
    if not usable:
        return 0.0
    samples = array("h", pcm_bytes[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


class EnergyVAD:
    """RMS threshold VAD with hangover so short pauses do not close an utterance."""

    def __init__(self, threshold_rms: float = 500.0, hangover_chunks: int = 2) -> None:
        self._threshold_rms = threshold_rms
        self._hangover_chunks = max(hangover_chunks, 0)
        self._silent_chunks = 0
        self._in_speech = False

    @classmethod
    def from_settings(cls, settings: Settings) -> "EnergyVAD":
        return cls(
            threshold_rms=settings.voice_vad_threshold_rms,
            hangover_chunks=settings.voice_vad_hangover_chunks,
        )

    @property
    def threshold_rms(self) -> float:
        return self._threshold_rms

    @property
    def hangover_chunks(self) -> int:
        return self._hangover_chunks

    def is_speech(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bool:
        if _rms_level(pcm_bytes) >= self._threshold_rms:
            self._silent_chunks = 0
            self._in_speech = True
            return True
        if not self._in_speech:
            return False
        self._silent_chunks += 1
        if self._silent_chunks <= self._hangover_chunks:
            return True
        self._in_speech = False
        return False


@asynccontextmanager
async def _open_client(
    http_client: httpx.AsyncClient | None, timeout_sec: float
) -> AsyncGenerator[httpx.AsyncClient]:
    if http_client is not None:
        yield http_client
        return
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        yield client


def _wrap_pcm_as_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes[: len(pcm_bytes) // 2 * 2])
    return buffer.getvalue()


class OpenAICompatibleSTT:
    """OpenAI-compatible /audio/transcriptions client."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._base_url = base_url or (settings.llm_base_url if settings else "")
        self._api_key = api_key or (settings.llm_api_key if settings else "")
        self._model = model or (settings.voice_stt_model if settings else "")
        self._http_client = http_client
        self._timeout_sec = timeout_sec

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        if not self._base_url.strip():
            raise ValueError("STT base URL is not set")
        if not self._model.strip():
            raise ValueError("STT model is not set")
        if not audio_bytes:
            raise ValueError("No audio to transcribe")

        url = f"{self._base_url.rstrip('/')}/audio/transcriptions"
        files = {"file": ("audio.wav", _wrap_pcm_as_wav(audio_bytes, sample_rate))}
        data = {"model": self._model}
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                response = await client.post(
                    url, data=data, files=files, headers=self._headers()
                )
        except httpx.TimeoutException as exc:
            raise TimeoutError("STT request timed out") from exc
        except httpx.InvalidURL as exc:
            raise ValueError(f"STT URL is not valid: {url}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"STT request failed: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(
                f"STT returned HTTP {response.status_code}: {response.text}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(
                f"STT response was not JSON: {response.text}"
            ) from exc
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise ValueError("STT response has no text")
        return text.strip()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}


class OpenAICompatibleTTS:
    """OpenAI-compatible /audio/speech client."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        voice: str = "",
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 60.0,
        response_format: str = "pcm",
    ) -> None:
        self._base_url = base_url or (settings.llm_base_url if settings else "")
        self._api_key = api_key or (settings.llm_api_key if settings else "")
        self._model = model or (settings.voice_tts_model if settings else "")
        self._voice = voice or (settings.voice_tts_voice if settings else "")
        self._http_client = http_client
        self._timeout_sec = timeout_sec
        self._response_format = response_format

    async def synthesize(self, text: str) -> TTSAudio:
        if not self._base_url.strip():
            raise ValueError("TTS base URL is not set")
        if not self._model.strip():
            raise ValueError("TTS model is not set")
        if not text.strip():
            raise ValueError("No text to synthesize")

        url = f"{self._base_url.rstrip('/')}/audio/speech"
        payload = {
            "model": self._model,
            "voice": self._voice,
            "input": text,
            "response_format": self._response_format,
        }
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                response = await client.post(
                    url, json=payload, headers=self._headers()
                )
        except httpx.TimeoutException as exc:
            raise TimeoutError("TTS request timed out") from exc
        except httpx.InvalidURL as exc:
            raise ValueError(f"TTS URL is not valid: {url}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"TTS request failed: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(
                f"TTS returned HTTP {response.status_code}: {response.text}"
            )
        return TTSAudio(response.content, audio_format=self._response_format)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}


class HttpJsonTTS:
    """Minimal JSON-POST adapter for VOICEVOX-style or custom HTTP TTS servers."""

    def __init__(
        self,
        url: str,
        *,
        text_field: str = "text",
        template: dict[str, Any] | None = None,
        audio_key: str = "audio",
        headers: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._url = url
        self._text_field = text_field
        self._template = template or {}
        self._audio_key = audio_key
        self._headers = headers or {}
        self._http_client = http_client
        self._timeout_sec = timeout_sec

    async def synthesize(self, text: str) -> TTSAudio:
        if not self._url.strip():
            raise ValueError("TTS URL is not set")
        payload = {**self._template, self._text_field: text}
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                response = await client.post(
                    self._url, json=payload, headers=self._headers
                )
        except httpx.TimeoutException as exc:
            raise TimeoutError("TTS request timed out") from exc
        except httpx.InvalidURL as exc:
            raise ValueError(f"TTS URL is not valid: {self._url}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"TTS request failed: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(
                f"TTS returned HTTP {response.status_code}: {response.text}"
            )
        content_type = (
            response.headers.get("content-type", "").split(";")[0].strip().lower()
        )
        body = response.content
        if content_type == "application/json":
            return _decode_json_audio(body, self._audio_key)
        audio_format = _FORMAT_BY_CONTENT_TYPE.get(content_type, "pcm16")
        return TTSAudio(body, audio_format=audio_format)


def _decode_json_audio(raw: bytes, audio_key: str) -> TTSAudio:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"TTS response was not JSON: {raw!r}") from exc
    encoded = payload.get(audio_key) if isinstance(payload, dict) else None
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"TTS JSON response has no {audio_key!r} field")
    try:
        audio_bytes = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError(f"TTS audio is not valid base64: {exc}") from exc
    raw_format = payload.get("format") if isinstance(payload, dict) else None
    audio_format = raw_format if isinstance(raw_format, str) and raw_format else "wav"
    return TTSAudio(audio_bytes, audio_format=audio_format)


class ChatClientVoiceLLM:
    """Adapts an existing LLMClient to the voice pipeline's LLM Protocol."""

    def __init__(
        self, llm_client: LLMClient, *, model: str = "", system_prompt: str = ""
    ) -> None:
        self._llm_client = llm_client
        self._model = model
        self._system_prompt = system_prompt

    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> str:
        messages: list[dict[str, Any]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.extend(history or [])
        messages.append({"role": "user", "content": user_text})
        response = await self._llm_client.chat(messages, model=self._model or None)
        return response.content


class VoiceProviderRegistry:
    """Named lookup for the providers a session can hot-swap between."""

    def __init__(self) -> None:
        self._llms: dict[str, VoiceLLMProvider] = {}
        self._tts: dict[str, TTSProvider] = {}
        self._stt: dict[str, STTProvider] = {}
        self._vad: dict[str, VADProvider] = {}

    def register_llm(self, name: str, provider: VoiceLLMProvider) -> None:
        self._llms[name] = provider

    def get_llm(self, name: str) -> VoiceLLMProvider:
        return _lookup(self._llms, name, "llm")

    def list_llms(self) -> list[str]:
        return sorted(self._llms)

    def register_tts(self, name: str, provider: TTSProvider) -> None:
        self._tts[name] = provider

    def get_tts(self, name: str) -> TTSProvider:
        return _lookup(self._tts, name, "tts")

    def list_tts(self) -> list[str]:
        return sorted(self._tts)

    def register_stt(self, name: str, provider: STTProvider) -> None:
        self._stt[name] = provider

    def get_stt(self, name: str) -> STTProvider:
        return _lookup(self._stt, name, "stt")

    def list_stt(self) -> list[str]:
        return sorted(self._stt)

    def register_vad(self, name: str, provider: VADProvider) -> None:
        self._vad[name] = provider

    def get_vad(self, name: str) -> VADProvider:
        return _lookup(self._vad, name, "vad")

    def list_vad(self) -> list[str]:
        return sorted(self._vad)


def _lookup[T](providers: dict[str, T], name: str, kind: str) -> T:
    try:
        return providers[name]
    except KeyError:
        raise KeyError(f"{kind} provider {name!r} is not registered") from None
