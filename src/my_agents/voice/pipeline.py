"""Cascaded VAD -> STT -> LLM -> TTS pipeline with hot-swappable providers."""

import asyncio
from dataclasses import dataclass
from typing import Any

from my_agents.result import AppError, Err, Ok, Result
from my_agents.voice.providers import (
    STTProvider,
    TTSAudio,
    TTSProvider,
    VADProvider,
    VoiceLLMProvider,
)


@dataclass(frozen=True, slots=True)
class VoiceTurnResult:
    transcript: str
    reply_text: str
    audio: TTSAudio
    cancelled: bool = False


class CascadeVoicePipeline:
    # shortcut: native asyncio cascade instead of heavy pipecat-ai/livekit-agents runtime; swap in Pipecat or LiveKit transport via the same Protocol interfaces when deploying WebRTC  # noqa: E501
    def __init__(
        self,
        *,
        vad: VADProvider,
        stt: STTProvider,
        llm: VoiceLLMProvider,
        tts: TTSProvider,
        max_utterance_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self._vad = vad
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._max_utterance_bytes = max_utterance_bytes
        self._buffer = bytearray()
        self._in_utterance = False
        self._task: asyncio.Task[Result[VoiceTurnResult, AppError]] | None = None

    def set_llm(self, llm: VoiceLLMProvider) -> None:
        self._llm = llm

    def set_tts(self, tts: TTSProvider) -> None:
        self._tts = tts

    def set_stt(self, stt: STTProvider) -> None:
        self._stt = stt

    def set_vad(self, vad: VADProvider) -> None:
        self._vad = vad

    def feed_chunk(
        self, pcm_bytes: bytes, sample_rate: int = 16000
    ) -> Result[bytes | None, AppError]:
        if self._vad.is_speech(pcm_bytes, sample_rate):
            self._buffer.extend(pcm_bytes)
            self._in_utterance = True
            if len(self._buffer) > self._max_utterance_bytes:
                self._buffer.clear()
                self._in_utterance = False
                return Err(
                    AppError(
                        "utterance_too_large",
                        f"Utterance exceeded {self._max_utterance_bytes} bytes",
                    )
                )
            return Ok(None)
        if not self._in_utterance:
            return Ok(None)
        self._in_utterance = False
        utterance = bytes(self._buffer)
        self._buffer.clear()
        return Ok(utterance or None)

    def reset_buffer(self) -> None:
        """Drop buffered audio so a barge-in cannot leak into the next turn."""
        self._buffer.clear()
        self._in_utterance = False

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
        self.cancel_current()
        # Resolve before create_task so the whole turn uses the accepted providers.
        task = asyncio.create_task(
            self._run(
                pcm_bytes,
                sample_rate,
                history,
                stt if stt is not None else self._stt,
                llm if llm is not None else self._llm,
                tts if tts is not None else self._tts,
            )
        )
        self._task = task
        try:
            return await task
        finally:
            if self._task is task:
                self._task = None

    def cancel_current(self) -> None:
        """Barge-in: abandon the in-flight turn; the awaiting caller sees cancel."""
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
        self.reset_buffer()

    async def _run(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        history: list[dict[str, Any]] | None,
        stt: STTProvider,
        llm: VoiceLLMProvider,
        tts: TTSProvider,
    ) -> Result[VoiceTurnResult, AppError]:
        transcript = await stt.transcribe(pcm_bytes, sample_rate)
        if isinstance(transcript, Err):
            return transcript
        text = transcript.value.strip()
        if not text:
            return Err(AppError("empty_transcript", "STT returned an empty transcript"))

        reply = await llm.generate(text, history)
        if isinstance(reply, Err):
            return reply

        audio = await tts.synthesize(reply.value)
        if isinstance(audio, Err):
            return audio

        return Ok(
            VoiceTurnResult(transcript=text, reply_text=reply.value, audio=audio.value)
        )
