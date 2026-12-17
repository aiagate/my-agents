from typing import Annotated

from pydantic import AfterValidator, Field


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty or whitespace")
    return value


Timeout = Annotated[int, Field(strict=True, gt=0)]
# Avoid regex `pattern` in tool JSON schemas: some constrained decoders treat `\S` as anchored `^\S$`.
NonEmpty = Annotated[str, Field(min_length=1), AfterValidator(_require_non_blank)]
