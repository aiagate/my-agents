import pytest
from flow_res import Ok

from my_agents.core.memory import normalize_memory_rel_path, parse_soul
from my_agents.core.types import AppErrorKind, SoulDocument
from tests.helpers import assert_err


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("", "is empty"),
        ("notes\\entry.md", "POSIX separators"),
        ("notes/\x00.md", "control characters"),
        ("/notes/entry.md", "must be relative"),
        ("notes/../entry.md", "non-normal segment"),
        ("notes/.private.md", "start with a dot"),
        ("notes/entry.txt", "must end with '.md'"),
    ],
)
def test_memory_path_validation(path: str, reason: str) -> None:
    assert_err(
        normalize_memory_rel_path(path),
        kind=AppErrorKind.VALIDATION,
        message_contains=reason,
    )


def test_memory_path_and_soul_parse() -> None:
    assert normalize_memory_rel_path("notes/entry.md") == Ok("notes/entry.md")
    assert parse_soul(" # Sora\n\n  Body  \n") == Ok(
        SoulDocument("Sora", "# Sora\n\n  Body")
    )
    assert_err(
        parse_soul("#   \nBody"),
        kind=AppErrorKind.VALIDATION,
        message_contains="heading needs a name",
    )
