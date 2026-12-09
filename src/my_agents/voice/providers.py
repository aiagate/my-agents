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
from typing import Any, Literal, Protocol

import httpx

from my_agents.config import Settings
from my_agents.llm import LLMClient
from my_agents.result import AppError, Err, Ok, Result

type AudioFormat = Literal["pcm16", "wav", "mp3"]

_FORMAT_BY_CONTENT_TYPE: dict[str, AudioFormat] = {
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
    audio_format: AudioFormat = "pcm16"


class VADProvider(Protocol):
    def is_speech(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bool: ...


class STTProvider(Protocol):
    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = 16000
    ) -> Result[str, AppError]: ...


class VoiceLLMProvider(Protocol):
    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> Result[str, AppError]: ...


class TTSProvider(Protocol):
    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]: ...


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


async def _read_error_snippet(response: httpx.Response, limit: int = 500) -> str:
    """Read at most ``limit`` bytes of a non-2xx body, then stop the stream."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        chunks.append(chunk[: limit - total])
        total += len(chunk)
        if total >= limit:
            break
    return b"".join(chunks).decode("utf-8", "replace")


async def _read_limited(
    response: httpx.Response, max_bytes: int
) -> Result[bytes, AppError]:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            return Err(
                AppError(
                    "tts_too_large",
                    f"TTS audio exceeded {max_bytes} bytes",
                )
            )
        chunks.append(chunk)
    return Ok(b"".join(chunks))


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

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = 16000
    ) -> Result[str, AppError]:
        if not self._base_url.strip():
            return Err(AppError("stt_not_configured", "STT base URL is not set"))
        if not self._model.strip():
            return Err(AppError("stt_not_configured", "STT model is not set"))
        if not audio_bytes:
            return Err(AppError("stt_empty_audio", "No audio to transcribe"))

        url = f"{self._base_url.rstrip('/')}/audio/transcriptions"
        files = {"file": ("audio.wav", _wrap_pcm_as_wav(audio_bytes, sample_rate))}
        data = {"model": self._model}
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                async with client.stream(
                    "POST", url, data=data, files=files, headers=self._headers()
                ) as response:
                    if response.status_code >= 400:
                        return Err(
                            AppError(
                                "stt_http_error",
                                f"STT returned HTTP {response.status_code}",
                                await _read_error_snippet(response, 500),
                            )
                        )
                    body = await response.aread()
        except httpx.TimeoutException:
            return Err(AppError("stt_timeout", "STT request timed out"))
        except httpx.HTTPError as exc:
            return Err(AppError("stt_transport_error", "STT request failed", str(exc)))
        except ValueError as exc:
            return Err(AppError("stt_invalid_url", "STT URL is not valid", str(exc)))

        try:
            payload = json.loads(body)
        except ValueError as exc:
            return Err(
                AppError("stt_invalid_json", "STT response was not JSON", str(exc))
            )
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            return Err(AppError("stt_invalid_response", "STT response has no text"))
        return Ok(text.strip())

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}


class OpenAICompatibleTTS:
    """OpenAI-compatible /audio/speech client that rejects oversized audio."""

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
        max_audio_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self._base_url = base_url or (settings.llm_base_url if settings else "")
        self._api_key = api_key or (settings.llm_api_key if settings else "")
        self._model = model or (settings.voice_tts_model if settings else "")
        self._voice = voice or (settings.voice_tts_voice if settings else "")
        self._http_client = http_client
        self._timeout_sec = timeout_sec
        self._max_audio_bytes = max_audio_bytes

    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]:
        if not self._base_url.strip():
            return Err(AppError("tts_not_configured", "TTS base URL is not set"))
        if not self._model.strip():
            return Err(AppError("tts_not_configured", "TTS model is not set"))
        if not text.strip():
            return Err(AppError("tts_empty_text", "No text to synthesize"))

        url = f"{self._base_url.rstrip('/')}/audio/speech"
        payload = {
            "model": self._model,
            "voice": self._voice,
            "input": text,
            "response_format": "pcm",
        }
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=self._headers()
                ) as response:
                    if response.status_code >= 400:
                        return Err(
                            AppError(
                                "tts_http_error",
                                f"TTS returned HTTP {response.status_code}",
                                await _read_error_snippet(response, 500),
                            )
                        )
                    audio = await _read_limited(response, self._max_audio_bytes)
        except httpx.TimeoutException:
            return Err(AppError("tts_timeout", "TTS request timed out"))
        except httpx.HTTPError as exc:
            return Err(AppError("tts_transport_error", "TTS request failed", str(exc)))
        except ValueError as exc:
            return Err(AppError("tts_invalid_url", "TTS URL is not valid", str(exc)))

        if isinstance(audio, Err):
            return Err(audio.error)
        return Ok(TTSAudio(audio.value))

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
        max_audio_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self._url = url
        self._text_field = text_field
        self._template = template or {}
        self._audio_key = audio_key
        self._headers = headers or {}
        self._http_client = http_client
        self._timeout_sec = timeout_sec
        self._max_audio_bytes = max_audio_bytes

    async def synthesize(self, text: str) -> Result[TTSAudio, AppError]:
        if not self._url.strip():
            return Err(AppError("tts_not_configured", "TTS URL is not set"))
        payload = {**self._template, self._text_field: text}
        try:
            async with _open_client(self._http_client, self._timeout_sec) as client:
                async with client.stream(
                    "POST", self._url, json=payload, headers=self._headers
                ) as response:
                    if response.status_code >= 400:
                        return Err(
                            AppError(
                                "tts_http_error",
                                f"TTS returned HTTP {response.status_code}",
                                await _read_error_snippet(response, 500),
                            )
                        )
                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";")[0]
                        .strip()
                        .lower()
                    )
                    body = await _read_limited(response, self._max_audio_bytes)
        except httpx.TimeoutException:
            return Err(AppError("tts_timeout", "TTS request timed out"))
        except httpx.HTTPError as exc:
            return Err(AppError("tts_transport_error", "TTS request failed", str(exc)))
        except ValueError as exc:
            return Err(AppError("tts_invalid_url", "TTS URL is not valid", str(exc)))

        if isinstance(body, Err):
            return Err(body.error)
        if content_type == "application/json":
            return _decode_json_audio(body.value, self._audio_key)
        audio_format = _FORMAT_BY_CONTENT_TYPE.get(content_type, "pcm16")
        return Ok(TTSAudio(body.value, audio_format=audio_format))


def _decode_json_audio(raw: bytes, audio_key: str) -> Result[TTSAudio, AppError]:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        return Err(AppError("tts_invalid_json", "TTS response was not JSON", str(exc)))
    encoded = payload.get(audio_key) if isinstance(payload, dict) else None
    if not isinstance(encoded, str) or not encoded:
        return Err(
            AppError(
                "tts_invalid_response", f"TTS JSON response has no {audio_key!r} field"
            )
        )
    try:
        audio_bytes = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        return Err(
            AppError("tts_invalid_response", "TTS audio is not valid base64", str(exc))
        )
    raw_format = payload.get("format") if isinstance(payload, dict) else None
    audio_format: AudioFormat = (
        raw_format if raw_format in ("pcm16", "wav", "mp3") else "wav"
    )
    return Ok(TTSAudio(audio_bytes, audio_format=audio_format))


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
    ) -> Result[str, AppError]:
        messages: list[dict[str, Any]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.extend(history or [])
        messages.append({"role": "user", "content": user_text})
        result = await self._llm_client.chat(messages, model=self._model or None)
        if isinstance(result, Err):
            return Err(result.error)
        return Ok(result.value.content)


def _lookup[T](providers: dict[str, T], name: str) -> Result[T, AppError]:
    provider = providers.get(name)
    if provider is None:
        return Err(
            AppError("provider_not_found", f"Provider {name!r} is not registered")
        )
    return Ok(provider)


class VoiceProviderRegistry:
    """Named lookup for the providers a session can hot-swap between."""

    def __init__(self) -> None:
        self._llms: dict[str, VoiceLLMProvider] = {}
        self._tts: dict[str, TTSProvider] = {}
        self._stt: dict[str, STTProvider] = {}
        self._vad: dict[str, VADProvider] = {}

    def register_llm(self, name: str, provider: VoiceLLMProvider) -> None:
        self._llms[name] = provider

    def get_llm(self, name: str) -> Result[VoiceLLMProvider, AppError]:
        return _lookup(self._llms, name)

    def list_llms(self) -> list[str]:
        return sorted(self._llms)

    def register_tts(self, name: str, provider: TTSProvider) -> None:
        self._tts[name] = provider

    def get_tts(self, name: str) -> Result[TTSProvider, AppError]:
        return _lookup(self._tts, name)

    def list_tts(self) -> list[str]:
        return sorted(self._tts)

    def register_stt(self, name: str, provider: STTProvider) -> None:
        self._stt[name] = provider

    def get_stt(self, name: str) -> Result[STTProvider, AppError]:
        return _lookup(self._stt, name)

    def list_stt(self) -> list[str]:
        return sorted(self._stt)

    def register_vad(self, name: str, provider: VADProvider) -> None:
        self._vad[name] = provider

    def get_vad(self, name: str) -> Result[VADProvider, AppError]:
        return _lookup(self._vad, name)

    def list_vad(self) -> list[str]:
        return sorted(self._vad)
