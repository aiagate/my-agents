import math
from collections.abc import Sequence
from typing import Annotated, Protocol

import httpx2
from flow_res import Err, Ok, Result
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from my_agents.core.types import AppError, AppErrorKind, SecretStr, redact_secrets
from my_agents.shell.settings import Settings

_EMBEDDING_TIMEOUT_SECONDS = 30.0


def _finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("embedding values must be numbers.")
    if not math.isfinite(value):
        raise ValueError("embedding values must be finite.")
    return float(value)


_EmbeddingValue = Annotated[float, BeforeValidator(_finite_number)]


class _EmbeddingItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    index: int = Field(strict=True)
    embedding: tuple[_EmbeddingValue, ...]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_EmbeddingItem, ...]


class EmbeddingProvider(Protocol):
    @property
    def model(self) -> str: ...

    async def embed(
        self, texts: Sequence[str]
    ) -> Result[tuple[tuple[float, ...], ...], AppError]: ...

    async def aclose(self) -> None: ...


def _llm_error(message: str, redactions: Sequence[SecretStr]) -> AppError:
    return AppError(AppErrorKind.LLM, redact_secrets(message, redactions))


class OpenAIEmbeddingProvider:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: SecretStr,
        http_client: httpx2.AsyncClient | None = None,
        redactions: Sequence[SecretStr] = (),
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._http_client = (
            http_client if http_client is not None else httpx2.AsyncClient()
        )
        self._redactions = tuple(redactions)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx2.AsyncClient | None = None,
        redactions: Sequence[SecretStr] = (),
    ) -> Result[OpenAIEmbeddingProvider, AppError]:
        model = settings.embedding_model
        if model is None:
            return Err(
                AppError(
                    AppErrorKind.VALIDATION,
                    "EMBEDDING_MODEL is required to build the embedding provider.",
                )
            )
        api_key = settings.resolved_embedding_api_key
        if api_key is None:
            return Err(
                AppError(
                    AppErrorKind.VALIDATION,
                    "EMBEDDING_API_KEY or LLM_API_KEY is required to build the "
                    "embedding provider.",
                )
            )
        return Ok(
            cls(
                model=model,
                base_url=settings.resolved_embedding_base_url,
                api_key=api_key,
                http_client=http_client,
                redactions=(*redactions, api_key),
            )
        )

    @property
    def model(self) -> str:
        return self._model

    async def embed(
        self, texts: Sequence[str]
    ) -> Result[tuple[tuple[float, ...], ...], AppError]:
        if not texts:
            return Ok(())
        try:
            response = await self._http_client.post(
                f"{self._base_url.rstrip('/')}/embeddings",
                json={"model": self._model, "input": list(texts)},
                headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
                timeout=_EMBEDDING_TIMEOUT_SECONDS,
            )
        except httpx2.HTTPError as exc:
            return Err(
                _llm_error(
                    f"Embedding request failed: {type(exc).__name__}: {exc}",
                    self._redactions,
                )
            )
        if response.status_code != 200:
            return Err(
                _llm_error(
                    f"Embedding request failed with HTTP {response.status_code}: "
                    f"{response.text}",
                    self._redactions,
                )
            )
        try:
            payload = _EmbeddingResponse.model_validate_json(response.text)
        except ValidationError:
            return Err(
                _llm_error(
                    "Embedding response is not valid JSON data.", self._redactions
                )
            )
        if len(payload.data) != len(texts):
            return Err(
                _llm_error(
                    f"Embedding response returned {len(payload.data)} vectors for "
                    f"{len(texts)} inputs.",
                    self._redactions,
                )
            )
        ordered = sorted(payload.data, key=lambda item: item.index)
        if tuple(item.index for item in ordered) != tuple(range(len(texts))):
            return Err(
                _llm_error(
                    "Embedding response indices must cover 0..N-1 without duplicates.",
                    self._redactions,
                )
            )
        dimension = len(ordered[0].embedding)
        if dimension == 0:
            return Err(
                _llm_error(
                    "Embedding response contains an empty vector.", self._redactions
                )
            )
        if any(len(item.embedding) != dimension for item in ordered):
            return Err(
                _llm_error(
                    "Embedding response vectors have mismatched dimensions.",
                    self._redactions,
                )
            )
        return Ok(tuple(tuple(number for number in item.embedding) for item in ordered))

    async def aclose(self) -> None:
        await self._http_client.aclose()
