"""Stable content keys for screenshot bytes shared by PWA endpoints and CUA recall."""

import hashlib
import re

_KEY_RE = re.compile(r"[0-9a-f]{64}\Z")


def screenshot_key(media_type: str, data: bytes) -> str:
    return hashlib.sha256(media_type.encode("ascii") + b"\0" + data).hexdigest()


def is_screenshot_key(key: str) -> bool:
    return bool(_KEY_RE.fullmatch(key))
