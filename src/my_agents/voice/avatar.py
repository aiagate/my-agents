"""Live2D / VRM avatar frames: expression, lipsync and WebSocket payloads."""

import io
import wave
from array import array
from dataclasses import dataclass
from math import sin, sqrt
from typing import Any, Literal

from my_agents.config import AvatarFormat

type AvatarExpression = Literal["idle", "thinking", "neutral", "happy", "surprised"]
type Viseme = Literal["sil", "aa", "ih", "ou"]

# Below this RMS the frame is treated as silence, so the mouth stays shut.
_SILENT_RMS = 0.005
_MOUTH_GAIN = 1.2
_POSITIVE_WORDS = (
    "happy",
    "great",
    "thank",
    "love",
    "wonderful",
    "嬉しい",
    "ありがとう",
    "すごい",
    "やった",
    "最高",
    "笑",
)

_LIVE2D_SHAPES: dict[AvatarExpression, tuple[float, float, float, float]] = {
    # eye_open, smile, brow, mouth_form
    "idle": (0.4, 0.0, 0.5, 0.5),
    "thinking": (0.7, 0.1, 0.3, 0.2),
    "neutral": (1.0, 0.0, 0.5, 0.5),
    "happy": (0.9, 1.0, 0.7, 1.0),
    "surprised": (1.0, 0.0, 1.0, 0.3),
}

_VRM_SHAPES: dict[AvatarExpression, tuple[float, ...]] = {
    # happy, surprised, relaxed, neutral, blink
    "idle": (0.0, 0.0, 1.0, 0.0, 0.5),
    "thinking": (0.0, 0.0, 0.5, 0.5, 0.2),
    "neutral": (0.0, 0.0, 0.0, 1.0, 0.0),
    "happy": (1.0, 0.0, 0.0, 0.0, 0.1),
    "surprised": (0.0, 1.0, 0.0, 0.0, 0.0),
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _wav_pcm16(data: bytes) -> tuple[bytes, int] | None:
    """Return (pcm16 frames, sample rate) for a valid 16-bit WAV, else None."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getsampwidth() != 2:
                return None
            return wav.readframes(wav.getnframes()), wav.getframerate()
    except (wave.Error, EOFError, OSError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class AvatarFrame:
    avatar_format: AvatarFormat
    timestamp_ms: int
    mouth_open: float
    viseme: Viseme
    expression: AvatarExpression
    speaking: bool
    parameters: dict[str, float]

    def to_ws_payload(self) -> dict[str, Any]:
        shape_key = "blendShapes" if self.avatar_format == "vrm" else "params"
        return {
            "type": "avatar_frame",
            "format": self.avatar_format,
            "timestamp_ms": self.timestamp_ms,
            "mouth_open": self.mouth_open,
            "viseme": self.viseme,
            "expression": self.expression,
            "speaking": self.speaking,
            shape_key: dict(self.parameters),
        }


class AvatarController:
    def __init__(
        self,
        avatar_format: AvatarFormat = "live2d",
        *,
        frame_duration_ms: int = 50,
        silent_rms: float = _SILENT_RMS,
        mouth_gain: float = _MOUTH_GAIN,
        positive_words: tuple[str, ...] = _POSITIVE_WORDS,
    ) -> None:
        self._avatar_format: AvatarFormat = avatar_format
        self._frame_duration_ms = max(1, frame_duration_ms)
        self._silent_rms = silent_rms
        self._mouth_gain = mouth_gain
        self._positive_words = positive_words

    @property
    def avatar_format(self) -> AvatarFormat:
        return self._avatar_format

    @property
    def frame_duration_ms(self) -> int:
        return self._frame_duration_ms

    def set_format(self, avatar_format: str) -> str:
        """Accept any format string; '' keeps the current one."""
        if avatar_format:
            self._avatar_format = avatar_format
        return self._avatar_format

    def infer_expression(self, text: str) -> AvatarExpression:
        lowered = text.lower()
        if any(word in lowered for word in self._positive_words):
            return "happy"
        if "!" in text or "！" in text:
            return "surprised"
        if "?" in text or "？" in text:
            return "thinking"
        return "neutral"

    def build_state_frame(
        self,
        expression: AvatarExpression,
        *,
        mouth_open: float = 0.0,
        viseme: Viseme = "sil",
        speaking: bool = False,
        timestamp_ms: int = 0,
    ) -> AvatarFrame:
        level = _clamp(mouth_open)
        parameters = (
            self._vrm_parameters(expression, level, viseme)
            if self._avatar_format == "vrm"
            else self._live2d_parameters(expression, level)
        )
        return AvatarFrame(
            avatar_format=self._avatar_format,
            timestamp_ms=timestamp_ms,
            mouth_open=level,
            viseme=viseme,
            expression=expression,
            speaking=speaking,
            parameters=parameters,
        )

    def build_lipsync_frames(
        self,
        audio_bytes: bytes,
        *,
        sample_rate: int = 24000,
        audio_format: str = "pcm16",
        reply_text: str = "",
        expression: AvatarExpression | None = None,
    ) -> list[AvatarFrame]:
        inferred = (
            expression if expression is not None else self.infer_expression(reply_text)
        )
        wav_decoded = _wav_pcm16(audio_bytes) if audio_format == "wav" else None
        if audio_format == "pcm16":
            frames = self._pcm_frames(audio_bytes, sample_rate, inferred)
        elif wav_decoded is not None:
            pcm, rate = wav_decoded
            frames = self._pcm_frames(pcm, rate, inferred)
        else:
            frames = self._envelope_frames(audio_bytes, inferred, reply_text)
        frames.append(
            self.build_state_frame(
                "idle", timestamp_ms=len(frames) * self._frame_duration_ms
            )
        )
        return frames

    def _live2d_parameters(
        self, expression: AvatarExpression, mouth_open: float
    ) -> dict[str, float]:
        eye_open, smile, brow, mouth_form = _LIVE2D_SHAPES[expression]
        return {
            "ParamMouthOpenY": mouth_open,
            "ParamMouthForm": mouth_form,
            "ParamEyeLOpen": eye_open,
            "ParamEyeROpen": eye_open,
            "ParamEyeLSmile": smile,
            "ParamEyeRSmile": smile,
            "ParamBrowLY": brow,
            "ParamBrowRY": brow,
        }

    def _vrm_parameters(
        self, expression: AvatarExpression, mouth_open: float, viseme: Viseme
    ) -> dict[str, float]:
        happy, surprised, relaxed, neutral, blink = _VRM_SHAPES[expression]
        return {
            "aa": mouth_open if viseme == "aa" else 0.0,
            "ih": mouth_open if viseme == "ih" else 0.0,
            "ou": mouth_open if viseme == "ou" else 0.0,
            "happy": happy,
            "surprised": surprised,
            "relaxed": relaxed,
            "neutral": neutral,
            "blink": blink,
        }

    def _pcm_frames(
        self, pcm: bytes, sample_rate: int, expression: AvatarExpression
    ) -> list[AvatarFrame]:
        window = max(1, sample_rate * self._frame_duration_ms // 1000) * 2
        pcm = pcm[: len(pcm) - len(pcm) % 2]
        frames: list[AvatarFrame] = []
        for index, start in enumerate(range(0, len(pcm), window)):
            samples = array("h", pcm[start : start + window])
            rms = (
                sqrt(sum(sample * sample for sample in samples) / len(samples)) / 32768
            )
            level = (
                0.0
                if rms < self._silent_rms
                else _clamp(sqrt(rms) * self._mouth_gain)
            )
            viseme: Viseme = "sil"
            if level >= 0.6:
                viseme = "aa"
            elif level >= 0.25:
                viseme = "ou"
            elif level > 0.0:
                viseme = "ih"
            frames.append(
                self.build_state_frame(
                    expression,
                    mouth_open=level,
                    viseme=viseme,
                    speaking=level > 0.0,
                    timestamp_ms=index * self._frame_duration_ms,
                )
            )
        return frames

    def _envelope_frames(
        self, audio_bytes: bytes, expression: AvatarExpression, reply_text: str
    ) -> list[AvatarFrame]:
        # shortcut: bytes / 16 approximates 128 kbps MP3 timing; decode audio only
        # if lipsync must match playback precisely.
        duration_ms = max(len(reply_text) * 120, len(audio_bytes) // 16)
        count = max(1, duration_ms // self._frame_duration_ms)
        visemes: tuple[Viseme, ...] = ("aa", "ih", "ou")
        return [
            self.build_state_frame(
                expression,
                mouth_open=0.35 + 0.35 * abs(sin(index * 0.9)),
                viseme=visemes[index % len(visemes)],
                speaking=True,
                timestamp_ms=index * self._frame_duration_ms,
            )
            for index in range(count)
        ]
