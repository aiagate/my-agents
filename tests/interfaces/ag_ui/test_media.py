from pathlib import Path

import pytest
from ag_ui import core

from my_agents.interfaces.ag_ui.media import validate_content
from my_agents.interfaces.attachments import AttachmentStore

_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
_PDF = b"%PDF-1.4\n%dummy\n"


async def _chunks(data: bytes):
    yield data


@pytest.mark.anyio
async def test_uploaded_media_roundtrip(tmp_path: Path) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"))
    img = await store.save_stream(_chunks(_PNG), content_type="image/png", filename="flyer.png")
    aud = await store.save_stream(_chunks(_WAV), content_type="audio/wav", filename="memo.wav")
    pdf = await store.save_stream(_chunks(_PDF), content_type="application/pdf", filename="chirashi.pdf")

    content = [
        {"type": "text", "text": "caption"},
        {
            "type": "image",
            "source": {"type": "file", "value": img.id, "mimeType": "image/jpeg"},
            "metadata": {"filename": "flyer.png", "path": "/etc/passwd", "size": 1},
        },
        {
            "type": "audio",
            "source": {"type": "file", "value": aud.id, "mimeType": "audio/wav"},
            "metadata": {"filename": "memo.wav"},
        },
        {
            "type": "document",
            "source": {"type": "file", "value": pdf.id, "mimeType": "application/pdf"},
            "metadata": {"filename": "chirashi.pdf"},
        },
    ]
    parts = core.UserMessage.model_validate({"id": "1", "content": content}).content
    result = validate_content(parts, store)

    assert result == [
        {"type": "text", "text": "caption"},
        {
            "type": "image",
            "source": {"type": "file", "value": img.id, "mimeType": "image/png"},
            "metadata": {"filename": "flyer.png", "path": img.path, "size": len(_PNG)},
        },
        {
            "type": "audio",
            "source": {"type": "file", "value": aud.id, "mimeType": "audio/wav"},
            "metadata": {"filename": "memo.wav", "path": aud.path, "size": len(_WAV)},
        },
        {
            "type": "document",
            "source": {"type": "file", "value": pdf.id, "mimeType": "application/pdf"},
            "metadata": {"filename": "chirashi.pdf", "path": pdf.path, "size": len(_PDF)},
        },
    ]


@pytest.mark.parametrize(
    "source",
    [
        {"type": "url", "value": "https://example.org/image"},
        {"type": "data", "mimeType": "image/png", "value": "AA=="},
        {"type": "file", "value": "missing.png"},
        {"type": "file", "value": "../secret.png"},
    ],
)
def test_unsupported_or_missing_attachment_rejected(tmp_path: Path, source: dict) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"))
    with pytest.raises(ValueError):
        validate_content([core.ImagePart.model_validate({"source": source})], store)


@pytest.mark.anyio
async def test_mismatched_part_kind_rejected(tmp_path: Path) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"))
    pdf = await store.save_stream(_chunks(_PDF), content_type="application/pdf", filename="a.pdf")
    part = core.ImagePart.model_validate({"source": {"type": "file", "value": pdf.id, "mimeType": "application/pdf"}})
    with pytest.raises(ValueError, match="mismatch"):
        validate_content([part], store)
