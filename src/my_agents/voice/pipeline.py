"""Cascaded VAD -> STT -> LLM -> TTS pipeline with hot-swappable providers."""

import asyncio
from dataclasses import dataclass
from typing import Any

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
    ) -> None:
        self._vad = vad
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._buffer = bytearray()
        self._in_utterance = False
        self._task: asyncio.Task[VoiceTurnResult] | None = None

    def set_llm(self, llm: VoiceLLMProvider) -> None:
        self._llm = llm

    def set_tts(self, tts: TTSProvider) -> None:
        self._tts = tts

    def set_stt(self, stt: STTProvider) -> None:
        self._stt = stt

    def set_vad(self, vad: VADProvider) -> None:
        self._vad = vad

    def feed_chunk(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bytes | None:
        """Accumulate speech; return the completed utterance when speech ends."""
        if self._vad.is_speech(pcm_bytes, sample_rate):
            self._buffer.extend(pcm_bytes)
            self._in_utterance = True
            return None
        if not self._in_utterance:
            return None
        self._in_utterance = False
        utterance = bytes(self._buffer)
        self._buffer.clear()
        return utterance or None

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
    ) -> VoiceTurnResult:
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
        # A second cancel would abort the turn's own cleanup (container teardown).
        if task is not None and not task.done() and not task.cancelling():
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
    ) -> VoiceTurnResult:
        text = (await stt.transcribe(pcm_bytes, sample_rate)).strip()
        if not text:
            raise ValueError("STT returned an empty transcript")

        reply = await llm.generate(text, history)
        audio = await tts.synthesize(reply)
        return VoiceTurnResult(transcript=text, reply_text=reply, audio=audio)
