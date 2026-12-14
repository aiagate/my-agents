"""Validate inline AG-UI attachments before handing them to the model."""

from base64 import b64decode
from typing import Any

from ag_ui import core

_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
_AUDIO_TYPES = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3"}
_MAX_BYTES = 10 * 1024 * 1024


def validate_content(content: str | list[core.InputContent]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        if not content.strip():
            raise ValueError("empty user message")
        return content
    parts: list[dict[str, Any]] = []
    remaining = _MAX_BYTES
    for part in content:
        if isinstance(part, core.TextPart):
            if part.text.strip():
                parts.append({"type": "text", "text": part.text})
            continue
        if not isinstance(part, core.ImagePart | core.AudioPart) or not isinstance(part.source, core.DataSource):
            raise ValueError("expected inline image or audio")
        mime, data = part.source.mime_type, part.source.value
        if not data or len(data) > 4 * ((remaining + 2) // 3):
            raise ValueError("empty or oversized attachment")
        remaining -= len(b64decode(data, validate=True))
        if remaining < 0:
            raise ValueError("attachments exceed 10 MiB")
        supported = _IMAGE_TYPES if isinstance(part, core.ImagePart) else _AUDIO_TYPES
        if mime not in supported:
            raise ValueError("unsupported attachment format")
        parts.append(part.model_dump(mode="json", by_alias=True, exclude_none=True))
    if not parts:
        raise ValueError("empty user message")
    return parts
