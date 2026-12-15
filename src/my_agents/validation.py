from typing import Annotated

from pydantic import Field

Timeout = Annotated[int, Field(strict=True, gt=0)]
NonEmpty = Annotated[str, Field(pattern=r"\S")]
