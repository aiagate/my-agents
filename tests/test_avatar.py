"""AvatarController: formats, expressions, lipsync frames."""

import io
import math
import wave
from array import array

import pytest

from my_agents.voice import AvatarController


def _pcm(amplitude: int, samples: int = 2400) -> bytes:
    return array("h", [amplitude] * samples).tobytes()


def _wav(amplitude: int, samples: int = 2400, rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(_pcm(amplitude, samples))
    return buffer.getvalue()


def test_default_format_and_state_frame() -> None:
    avatar = AvatarController()
    assert avatar.avatar_format == "live2d"
    frame = avatar.build_state_frame("happy", mouth_open=2.0, viseme="aa", speaking=True)

    assert frame.mouth_open == 1.0  # clamped
    assert frame.speaking is True
    payload = frame.to_ws_payload()
    assert payload["format"] == "live2d"
    assert "params" in payload and "blendShapes" not in payload
    assert payload["params"]["ParamMouthOpenY"] == 1.0
    assert set(payload["params"]) >= {"ParamEyeLOpen", "ParamEyeROpen", "ParamBrowLY"}


def test_vrm_uses_blend_shapes() -> None:
    avatar = AvatarController("vrm")
    frame = avatar.build_state_frame("happy", mouth_open=0.5, viseme="ih")
    payload = frame.to_ws_payload()

    assert "blendShapes" in payload and "params" not in payload
    assert payload["blendShapes"]["ih"] == 0.5
    assert payload["blendShapes"]["aa"] == 0.0
    assert payload["blendShapes"]["happy"] == 1.0


def test_any_format_is_accepted() -> None:
    avatar = AvatarController()
    assert avatar.set_format("custom-rig") == "custom-rig"
    assert avatar.set_format("") == "custom-rig"  # empty keeps the current format
    payload = avatar.build_state_frame("neutral").to_ws_payload()
    assert payload["format"] == "custom-rig"
    assert "params" in payload  # anything but vrm uses params


def test_customizable_parameters() -> None:
    avatar = AvatarController("vrm", frame_duration_ms=100, silent_rms=0.5, mouth_gain=0.1)
    assert avatar.frame_duration_ms == 100
    frames = avatar.build_lipsync_frames(_pcm(100), audio_format="pcm16")
    assert frames[0].mouth_open == 0.0  # below the custom silence threshold


def test_lipsync_frames_follow_audio_level() -> None:
    avatar = AvatarController(mouth_gain=10.0)
    frames = avatar.build_lipsync_frames(_pcm(20_000), sample_rate=24000, reply_text="hello")

    speaking = [frame for frame in frames if frame.speaking]
    assert speaking, "loud audio must produce speaking frames"
    assert any(frame.viseme == "aa" for frame in speaking)
    assert frames[-1].expression == "idle"
    assert frames[-1].speaking is False
    assert frames[-1].timestamp_ms == (len(frames) - 1) * avatar.frame_duration_ms


def test_silent_pcm_keeps_mouth_shut() -> None:
    avatar = AvatarController()
    frames = avatar.build_lipsync_frames(_pcm(0), sample_rate=24000)
    assert all(frame.mouth_open == 0.0 and not frame.speaking for frame in frames)


def test_wav_audio_is_decoded() -> None:
    avatar = AvatarController(mouth_gain=10.0)
    frames = avatar.build_lipsync_frames(_wav(20_000, samples=4800), audio_format="wav")
    # 4800 samples at 24 kHz with 50 ms frames -> 4 speech frames + 1 idle.
    assert len(frames) == 5
    assert any(frame.speaking for frame in frames[:-1])


def test_encoded_audio_falls_back_to_envelope() -> None:
    avatar = AvatarController()
    frames = avatar.build_lipsync_frames(b"\xff" * 8000, audio_format="mp3", reply_text="hi")
    assert len(frames) > 1
    assert all(frame.speaking for frame in frames[:-1])
    assert {frame.viseme for frame in frames[:-1]} <= {"aa", "ih", "ou"}


@pytest.mark.parametrize(
    ("text", "expression"),
    [
        ("great job", "happy"),
        ("ありがとう", "happy"),
        ("really?!", "surprised"),
        ("are you there?", "thinking"),
        ("plain statement", "neutral"),
    ],
)
def test_infer_expression(text: str, expression: str) -> None:
    assert AvatarController().infer_expression(text) == expression


def test_custom_positive_words() -> None:
    avatar = AvatarController(positive_words=("yay",))
    assert avatar.infer_expression("yay") == "happy"
    assert avatar.infer_expression("great") == "neutral"


def test_frame_duration_defaults_are_positive() -> None:
    assert AvatarController(frame_duration_ms=0).frame_duration_ms == 1
    assert math.isclose(AvatarController().build_state_frame("idle", mouth_open=-1).mouth_open, 0.0)
