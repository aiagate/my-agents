import re
import unicodedata

_CONTROL_ALLOWED = frozenset({"\n", "\r", "\t"})
_SINGLE_LINE_BREAKS = ("\r", "\n", "\t", "\u2028", "\u2029")
_MARKER = "UNTRUSTED_EVENT"


def _strip_controls(text: str) -> str:
    return "".join(
        char
        for char in text
        if char in _CONTROL_ALLOWED or unicodedata.category(char) not in {"Cc", "Cf"}
    )


def _defang(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return (
        re.sub(rf"{re.escape(_MARKER)}(?!_)", f"{_MARKER}_", normalized)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def sanitize_untrusted(text: str) -> str:
    printable = _strip_controls(text).replace("\u2028", " ").replace("\u2029", " ")
    return _defang(printable)


def sanitize_single_line(text: str) -> str:
    printable = _strip_controls(text)
    for separator in _SINGLE_LINE_BREAKS:
        printable = printable.replace(separator, " ")
    return _defang(" ".join(printable.split()))


def fence_untrusted(text: str, nonce: str) -> str:
    safe_nonce = sanitize_single_line(nonce)
    return (
        f'<<{_MARKER} nonce="{safe_nonce}">>\n'
        f"{sanitize_untrusted(text)}\n"
        f'<<END_{_MARKER} nonce="{safe_nonce}">>'
    )
