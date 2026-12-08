import io
import math
import struct
import wave

import pytest

from my_agents.result import Err, Ok
from my_agents.voice.avatar import AvatarController

LIVE2D_KEYS = {
    "ParamMouthOpenY",
    "ParamMouthForm",
    "ParamEyeLOpen",
    "ParamEyeROpen",
    "ParamEyeLSmile",
    "ParamEyeRSmile",
    "ParamBrowLY",
    "ParamBrowRY",
}
VRM_KEYS = {"aa", "ih", "ou", "happy", "surprised", "relaxed", "neutral", "blink"}
EXPRESSIONS = ("idle", "thinking", "neutral", "happy", "surprised")


def _sine_pcm16(
    sample_rate: int = 24000,
    count: int = 2400,
    frequency: float = 220.0,
    amplitude: float = 0.8,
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


def _wav_bytes(pcm: bytes, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def test_live2d_keys_payload_and_clamp() -> None:
    controller = AvatarController()

    frame = controller.build_state_frame(
        "happy", mouth_open=0.4, viseme="aa", speaking=True, timestamp_ms=100
    )

    assert frame.avatar_format == "live2d"
    assert set(frame.parameters) == LIVE2D_KEYS
    assert frame.parameters["ParamMouthOpenY"] == 0.4
    assert all(0.0 <= value <= 1.0 for value in frame.parameters.values())
    assert frame.to_ws_payload() == {
        "type": "avatar_frame",
        "format": "live2d",
        "timestamp_ms": 100,
        "mouth_open": 0.4,
        "viseme": "aa",
        "expression": "happy",
        "speaking": True,
        "params": frame.parameters,
    }
    assert "blendShapes" not in frame.to_ws_payload()

    assert controller.build_state_frame("happy", mouth_open=-1.0).mouth_open == 0.0
    assert controller.build_state_frame("happy", mouth_open=9.0).mouth_open == 1.0


def test_vrm_keys_payload_and_clamp() -> None:
    controller = AvatarController("vrm")

    frame = controller.build_state_frame(
        "happy", mouth_open=0.4, viseme="ou", speaking=True
    )

    assert frame.avatar_format == "vrm"
    assert set(frame.parameters) == VRM_KEYS
    assert frame.parameters["ou"] == 0.4
    assert frame.parameters["aa"] == 0.0
    assert frame.parameters["ih"] == 0.0
    assert frame.parameters["happy"] == 1.0
    assert all(0.0 <= value <= 1.0 for value in frame.parameters.values())
    payload = frame.to_ws_payload()
    assert payload["format"] == "vrm"
    assert payload["blendShapes"] == frame.parameters
    assert "params" not in payload

    assert controller.build_state_frame("happy", mouth_open=5.0).mouth_open == 1.0


def test_all_parameters_stay_in_range() -> None:
    live2d = AvatarController("live2d")
    vrm = AvatarController("vrm")

    for expression in EXPRESSIONS:
        for mouth_open in (-1.0, 0.0, 0.5, 2.0):
            live2d_frame = live2d.build_state_frame(expression, mouth_open=mouth_open)
            vrm_frame = vrm.build_state_frame(expression, mouth_open=mouth_open)
            assert all(
                0.0 <= value <= 1.0 for value in live2d_frame.parameters.values()
            )
            assert all(0.0 <= value <= 1.0 for value in vrm_frame.parameters.values())


def test_set_format_switches_and_rejects_unknown() -> None:
    controller = AvatarController()

    switched = controller.set_format("vrm")
    assert isinstance(switched, Ok)
    assert switched.value == "vrm"
    assert controller.avatar_format == "vrm"

    rejected = controller.set_format("unknown")
    assert isinstance(rejected, Err)
    assert rejected.error.code == "invalid_avatar_format"
    assert controller.avatar_format == "vrm"


def test_silent_pcm16_keeps_mouth_closed() -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(b"\x00\x00" * 24000, audio_format="pcm16")

    assert len(frames) > 1
    assert all(frame.mouth_open == 0.0 for frame in frames)
    assert all(frame.viseme == "sil" for frame in frames)


def test_loud_sine_opens_mouth() -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(_sine_pcm16(), audio_format="pcm16")

    assert max(frame.mouth_open for frame in frames) > 0.3
    assert any(frame.speaking for frame in frames)
    assert any(frame.viseme == "aa" for frame in frames)


@pytest.mark.parametrize(
    ("audio", "audio_format"),
    [
        (_sine_pcm16(), "pcm16"),
        (_wav_bytes(_sine_pcm16()), "wav"),
        (b"\xff\xfb\x90\x00" * 100, "mp3"),
    ],
)
def test_tail_frame_closes_avatar(audio: bytes, audio_format: str) -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(
        audio,
        audio_format=audio_format,  # type: ignore[arg-type]
        reply_text="hello there",
    )

    assert len(frames) > 1
    tail = frames[-1]
    assert tail.speaking is False
    assert tail.mouth_open == 0.0
    assert tail.viseme == "sil"
    assert tail.expression == "idle"
    assert tail.timestamp_ms == (len(frames) - 1) * 50


def test_wav_uses_its_own_sample_rate() -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(
        _wav_bytes(_sine_pcm16(sample_rate=16000, count=1600), sample_rate=16000),
        audio_format="wav",
    )

    assert frames[1].timestamp_ms - frames[0].timestamp_ms == 50
    assert len(frames) == 3


def test_invalid_wav_falls_back_without_raising() -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(
        b"not a wav file", audio_format="wav", reply_text="fallback please"
    )

    assert len(frames) > 1
    assert frames[-1].expression == "idle"


def test_empty_audio_yields_only_closing_frame() -> None:
    controller = AvatarController()

    frames = controller.build_lipsync_frames(b"", audio_format="pcm16")

    assert len(frames) == 1
    assert frames[0].expression == "idle"
    assert frames[0].mouth_open == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Great job!", "happy"),
        ("ありがとう", "happy"),
        ("What?!", "surprised"),
        ("Are you there?", "thinking"),
        ("Hello.", "neutral"),
        ("", "neutral"),
    ],
)
def test_infer_expression(text: str, expected: str) -> None:
    assert AvatarController().infer_expression(text) == expected
