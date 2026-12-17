import pytest
from pydantic import TypeAdapter, ValidationError

from my_agents.validation import NonEmpty, Timeout


def test_non_empty_rejects_blank_without_emitting_regex_pattern() -> None:
    adapter = TypeAdapter(NonEmpty)
    schema = adapter.json_schema()
    assert schema == {"minLength": 1, "type": "string"}
    assert "pattern" not in schema

    assert adapter.validate_python(" echo hi ") == " echo hi "
    for bad in ("", " ", "\n\t"):
        with pytest.raises(ValidationError):
            adapter.validate_python(bad)


def test_timeout_accepts_only_positive_integers() -> None:
    adapter = TypeAdapter(Timeout)
    assert adapter.validate_python(1) == 1
    for bad in (0, -5, True, 1.5, "10"):
        with pytest.raises(ValidationError):
            adapter.validate_python(bad)
