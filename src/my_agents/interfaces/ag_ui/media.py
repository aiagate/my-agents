"""Validate AG-UI user content and resolve uploaded file attachments."""

from typing import Any

from ag_ui import core

from my_agents.interfaces.attachments import AttachmentStore, sanitize_display_filename


def validate_content(
    content: str | list[core.InputContent],
    attachments: AttachmentStore | None = None,
) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        if not content.strip():
            raise ValueError("empty user message")
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, core.TextPart):
            if part.text.strip():
                parts.append({"type": "text", "text": part.text})
            continue
        if not isinstance(part, core.ImagePart | core.AudioPart | core.DocumentPart) or not isinstance(
            part.source, core.FileSource
        ):
            raise ValueError("expected text or uploaded attachment")
        if attachments is None:
            raise ValueError("attachments are not configured")
        try:
            record = attachments.resolve_existing(part.source.value)
        except (FileNotFoundError, OSError) as exc:
            raise ValueError("unknown attachment") from exc
        if part.type != record.kind:
            raise ValueError("attachment type mismatch")
        raw_name = (
            part.metadata.get("filename")
            if isinstance(part.metadata, dict) and isinstance(part.metadata.get("filename"), str)
            else None
        )
        filename = sanitize_display_filename(raw_name, record.filename)
        parts.append(
            {
                "type": record.kind,
                "source": {"type": "file", "value": record.id, "mimeType": record.mime_type},
                "metadata": {"filename": filename, "path": record.path, "size": record.size},
            }
        )
    if not parts:
        raise ValueError("empty user message")
    return parts
