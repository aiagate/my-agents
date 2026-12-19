"""Stream-backed attachment storage under workspace/attachments with strict boundary checks."""

from __future__ import annotations

import os
import re
import stat
import tempfile
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import unquote
from uuid import uuid4

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

type AttachmentKind = Literal["image", "audio", "document"]

_MIME_ALIASES: dict[str, str] = {
    "image/jpg": "image/jpeg",
    "audio/x-wav": "audio/wav",
    "audio/mp3": "audio/mpeg",
}

_EXT_BY_MIME: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
    "application/pdf": ".pdf",
}

_KIND_BY_MIME: dict[str, AttachmentKind] = {
    "image/png": "image",
    "image/jpeg": "image",
    "image/gif": "image",
    "image/webp": "image",
    "audio/wav": "audio",
    "audio/mpeg": "audio",
    "application/pdf": "document",
}

_ATTACHMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(?:png|jpg|gif|webp|wav|mp3|pdf)$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


class AttachmentTooLargeError(ValueError):
    """Raised when an uploaded attachment exceeds the configured byte limit."""


@dataclass(frozen=True, slots=True)
class AttachmentRecord:
    id: str
    kind: AttachmentKind
    mime_type: str
    filename: str
    path: str
    size: int

    def to_api_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "mimeType": self.mime_type,
            "filename": self.filename,
            "path": self.path,
            "size": self.size,
        }


def normalize_mime(mime_type: str | None) -> str:
    if not mime_type:
        return ""
    raw = mime_type.split(";", 1)[0].strip().lower()
    return _MIME_ALIASES.get(raw, raw)


def detect_media_type(header: bytes, declared_mime: str | None = None) -> str | None:
    """Sniff supported image/audio/PDF media types from file header bytes."""
    detected: str | None = None
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        detected = "image/png"
    elif header.startswith(b"\xff\xd8\xff"):
        detected = "image/jpeg"
    elif header.startswith((b"GIF87a", b"GIF89a")):
        detected = "image/gif"
    elif len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        detected = "image/webp"
    elif len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        detected = "audio/wav"
    elif header.startswith(b"%PDF-"):
        detected = "application/pdf"
    elif header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        detected = "audio/mpeg"

    if detected is None:
        return None
    declared = normalize_mime(declared_mime)
    if declared and declared != "application/octet-stream" and declared != detected:
        return None
    return detected


def part_kind(mime_type: str) -> AttachmentKind:
    canonical = normalize_mime(mime_type)
    if canonical not in _KIND_BY_MIME:
        raise ValueError(f"unsupported attachment format: {mime_type}")
    return _KIND_BY_MIME[canonical]


def sanitize_display_filename(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    decoded = unquote(raw).replace("\\", "/")
    name = Path(decoded).name.strip()
    name = "".join(ch for ch in name if ch.isprintable() and ch not in "\r\n\t")
    return name[:120] if name else fallback


def _safe_stem(filename: str) -> str:
    stem = _SAFE_STEM_RE.sub("_", Path(filename).stem).strip("_")
    return stem[:40]


def _open_regular_readonly(path: Path) -> int:
    if path.is_symlink():
        raise FileNotFoundError(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FileNotFoundError(path)
    except BaseException:
        os.close(fd)
        raise
    return fd


class AttachmentStore:
    """Persist and serve uploaded attachments inside workspace/attachments."""

    def __init__(
        self,
        workspace_path: Path,
        *,
        agent_workspace_path: Path,
        max_bytes: int = MAX_ATTACHMENT_BYTES,
    ) -> None:
        self._workspace_path = workspace_path
        self._agent_workspace_path = agent_workspace_path
        self.max_bytes = max_bytes

    @property
    def root(self) -> Path:
        return self._workspace_path / "attachments"

    def _ensure_root(self) -> Path:
        root = self.root
        if root.is_symlink():
            raise OSError(f"refusing to use symlink attachment directory: {root}")
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or not root.is_dir():
            raise OSError(f"invalid attachment directory: {root}")
        return root

    def _validated_path(self, attachment_id: str) -> Path:
        if not _ATTACHMENT_ID_RE.fullmatch(attachment_id) or ".." in attachment_id:
            raise ValueError("invalid attachment id")
        root = self.root
        if root.is_symlink() or not root.is_dir():
            raise FileNotFoundError(attachment_id)
        candidate = root / attachment_id
        resolved_root = root.resolve()
        if candidate.is_symlink() or candidate.parent.resolve() != resolved_root:
            raise FileNotFoundError(attachment_id)
        return candidate

    async def save_stream(
        self,
        chunks: AsyncIterator[bytes],
        *,
        content_type: str | None = None,
        filename: str | None = None,
    ) -> AttachmentRecord:
        declared = normalize_mime(content_type)
        if declared and declared != "application/octet-stream" and declared not in _KIND_BY_MIME:
            raise ValueError("unsupported attachment format")

        root = self._ensure_root()
        fd, tmp_name = tempfile.mkstemp(dir=root, prefix=".tmp-")
        total = 0
        head = bytearray()
        try:
            with os.fdopen(fd, "wb") as handle:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > self.max_bytes:
                        raise AttachmentTooLargeError(f"attachment exceeds {self.max_bytes} bytes")
                    if len(head) < 16:
                        head.extend(chunk[: 16 - len(head)])
                    handle.write(chunk)
            if total == 0:
                raise ValueError("empty attachment")
            mime = detect_media_type(bytes(head), declared or None)
            if mime is None:
                raise ValueError("unsupported or mismatched attachment format")
            ext = _EXT_BY_MIME[mime]
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
            display_name = sanitize_display_filename(filename, f"attachment{ext}")
            stem = _safe_stem(display_name)
            suffix = f"_{stem}" if stem else ""
            attachment_id = f"{stamp}_{uuid4().hex[:12]}{suffix}{ext}"
            target = root / attachment_id
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

        return AttachmentRecord(
            id=attachment_id,
            kind=_KIND_BY_MIME[mime],
            mime_type=mime,
            filename=display_name,
            path=str(self._agent_workspace_path / "attachments" / attachment_id),
            size=total,
        )

    def resolve_existing(self, attachment_id: str) -> AttachmentRecord:
        path = self._validated_path(attachment_id)
        fd = _open_regular_readonly(path)
        try:
            size = os.fstat(fd).st_size
            head = os.read(fd, 16)
        finally:
            os.close(fd)
        if size <= 0:
            raise ValueError("empty attachment")
        mime = detect_media_type(head)
        if mime is None:
            raise ValueError("unsupported attachment format")
        return AttachmentRecord(
            id=attachment_id,
            kind=_KIND_BY_MIME[mime],
            mime_type=mime,
            filename=attachment_id,
            path=str(self._agent_workspace_path / "attachments" / attachment_id),
            size=size,
        )

    def open_stream(self, attachment_id: str, *, chunk_size: int = 65536) -> tuple[AttachmentRecord, Iterator[bytes]]:
        path = self._validated_path(attachment_id)
        fd = _open_regular_readonly(path)
        try:
            size = os.fstat(fd).st_size
            head = os.read(fd, 16)
            mime = detect_media_type(head)
            if size <= 0 or mime is None:
                raise ValueError("unsupported attachment format")
        except BaseException:
            os.close(fd)
            raise

        record = AttachmentRecord(
            id=attachment_id,
            kind=_KIND_BY_MIME[mime],
            mime_type=mime,
            filename=attachment_id,
            path=str(self._agent_workspace_path / "attachments" / attachment_id),
            size=size,
        )

        def chunks() -> Iterator[bytes]:
            try:
                if head:
                    yield head
                while chunk := os.read(fd, chunk_size):
                    yield chunk
            finally:
                os.close(fd)

        return record, chunks()
