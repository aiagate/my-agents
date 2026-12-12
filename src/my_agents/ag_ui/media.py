"""Translate inline AG-UI attachments to the shared Chat Completions history."""

from base64 import b64decode
from typing import Any

from ag_ui import core

_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
_AUDIO_FORMATS = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}
_MAX_BYTES = 10 * 1024 * 1024


def to_openai(content: str | list[core.InputContent]) -> str | list[dict[str, Any]]:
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
        if isinstance(part, core.ImagePart) and mime in _IMAGE_TYPES:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        elif isinstance(part, core.AudioPart) and mime in _AUDIO_FORMATS:
            parts.append({"type": "input_audio", "input_audio": {"format": _AUDIO_FORMATS[mime], "data": data}})
        else:
            raise ValueError("unsupported attachment format")
    if not parts:
        raise ValueError("empty user message")
    return parts


def to_ag_ui(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        match part:
            case {"type": "text", "text": str(text)}:
                parts.append({"type": "text", "text": text})
                continue
            case {"type": "image_url", "image_url": {"url": str(url)}}:
                prefix, sep, data = url.partition(";base64,")
                mime = prefix.removeprefix("data:")
                if not sep or not prefix.startswith("data:") or mime not in _IMAGE_TYPES:
                    raise ValueError("invalid image source")
                kind = "image"
            case {"type": "input_audio", "input_audio": {"format": ("mp3" | "wav") as fmt, "data": str(data)}}:
                mime = "audio/mpeg" if fmt == "mp3" else "audio/wav"
                kind = "audio"
            case _:
                raise ValueError("invalid history attachment")
        parts.append({"type": kind, "source": {"type": "data", "mimeType": mime, "value": data}})
    return parts
