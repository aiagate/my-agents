"""OpenAI-compatible chat client."""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from my_agents.config import Settings


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> LLMResponse: ...


class _Function(BaseModel):
    name: str = Field(min_length=1)
    arguments: dict[str, Any]

    @field_validator("arguments", mode="before")
    @classmethod
    def decode_arguments(cls, value: Any) -> Any:
        return json.loads(value.strip() or "{}") if isinstance(value, str) else value


class _Call(BaseModel):
    id: str | None = None
    function: _Function


class _Message(BaseModel):
    content: str | None = None
    tool_calls: list[_Call] | None = None


class _Choice(BaseModel):
    message: _Message


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    usage: TokenUsage | None = None


class OpenAICompatibleLLMClient:
    def __init__(
        self, settings: Settings, *, http_client: httpx.AsyncClient | None = None, timeout_sec: float = 120.0
    ) -> None:
        self._settings = settings
        self._http_client = http_client
        self._timeout_sec = timeout_sec

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        model_name = model or self._settings.llm_model
        if not self._settings.llm_base_url.strip() or not model_name.strip():
            raise RuntimeError("LLM_BASE_URL and LLM_MODEL are required")
        payload: dict[str, Any] = {"model": model_name, "messages": messages}
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = response_format
        url = f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.llm_api_key}"}

        async def post(client: httpx.AsyncClient) -> httpx.Response:
            return await client.post(url, json=payload, headers=headers, timeout=self._timeout_sec)

        try:
            if self._http_client is None:
                async with httpx.AsyncClient() as client:
                    response = await post(client)
            else:
                response = await post(self._http_client)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"LLM returned HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        raw = response.json()
        completion = _Completion.model_validate(raw)
        message = completion.choices[0].message
        usage = completion.usage or TokenUsage()
        return LLMResponse(
            message.content or "",
            tuple(
                ToolCall(c.id if c.id is not None else str(i), c.function.name, c.function.arguments)
                for i, c in enumerate(message.tool_calls or [])
            ),
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            raw,
        )
