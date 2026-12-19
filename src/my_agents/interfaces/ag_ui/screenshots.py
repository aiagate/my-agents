"""Move CUA screenshots out of PWA snapshots while keeping them fetchable by content key."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any

from my_agents.screenshot_keys import is_screenshot_key, screenshot_key

_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


def _screenshot(block: dict[str, Any]) -> tuple[str, bytes | None, str] | None:
    media_type = block.get("media_type")
    data = block.get("data")
    if block.get("kind") != "binary" or media_type not in _IMAGE_TYPES or not isinstance(data, str) or not data:
        return None
    try:
        raw = base64.b64decode(data.encode("ascii") + b"=" * (-len(data) % 4), altchars=b"-_", validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raw = None
    digest = (
        screenshot_key(media_type, raw)
        if raw is not None
        else hashlib.sha256(media_type.encode("ascii") + b"\0" + data.encode("utf-8")).hexdigest()
    )
    return media_type, raw or None, digest


def _blocks(content: str) -> list[Any] | None:
    if not content.startswith("["):
        return None
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, list) else None


def sanitize_tool_content(content: str) -> str:
    """Replace binary image blocks in a tool result with small on-demand references."""
    blocks = _blocks(content)
    if blocks is None:
        return content
    cleaned: list[Any] = []
    changed = False
    for block in blocks:
        image = _screenshot(block) if isinstance(block, dict) else None
        if image is None:
            cleaned.append(block)
            continue
        media_type, _, key = image
        cleaned.append({"type": "screenshot", "key": key, "mediaType": media_type})
        changed = True
    if not changed:
        return content
    return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))


def find_screenshot(content: str, key: str) -> tuple[str, bytes] | None:
    """Return the image matching a content key, never another image at an old index."""
    if not is_screenshot_key(key):
        return None
    blocks = _blocks(content)
    if blocks is None:
        return None
    for block in blocks:
        image = _screenshot(block) if isinstance(block, dict) else None
        if image is None:
            continue
        media_type, raw, digest = image
        if digest == key and raw is not None:
            return media_type, raw
    return None
