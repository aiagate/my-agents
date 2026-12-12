import pytest
from ag_ui import core

from my_agents.ag_ui.media import to_ag_ui, to_openai


def test_inline_media_roundtrip() -> None:
    content = [
        {"type": "text", "text": "caption"},
        {"type": "image", "source": {"type": "data", "mimeType": "image/jpeg", "value": "AA=="}},
        {"type": "audio", "source": {"type": "data", "mimeType": "audio/mpeg", "value": "AQ=="}},
    ]
    parts = core.UserMessage.model_validate({"id": "1", "content": content}).content
    result = to_openai(parts)
    assert result == [
        {"type": "text", "text": "caption"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        {"type": "input_audio", "input_audio": {"format": "mp3", "data": "AQ=="}},
    ]
    assert to_ag_ui(result) == content


@pytest.mark.parametrize(
    "source",
    [
        {"type": "url", "value": "https://example.org/image"},
        {"type": "file", "value": "example"},
        {"type": "data", "mimeType": "image/svg+xml", "value": "AA=="},
        {"type": "data", "mimeType": "image/png", "value": "??"},
        {"type": "data", "mimeType": "audio/wav", "value": "AA=="},
    ],
)
def test_unsupported_image_rejected(source: dict) -> None:
    with pytest.raises(ValueError):
        to_openai([core.ImagePart.model_validate({"source": source})])


def test_payload_limit_is_aggregate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("my_agents.ag_ui.media._MAX_BYTES", 1)
    image = core.ImagePart(source=core.DataSource(value="AA==", mime_type="image/png"))
    with pytest.raises(ValueError):
        to_openai([image, image])
