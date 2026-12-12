"""OpenAI-compatible chat client."""

import json
from collections.abc import Callable
from contextlib import nullcontext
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


async def _read_stream(response: httpx.Response, on_delta: Callable[[str], None]) -> dict[str, Any]:
    """Forward text immediately, but never execute an unfinished tool request."""
    text: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage = None
    finished = False
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError("LLM stream returned an error")
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk["choices"]:
            if choice.get("index", 0) != 0:
                continue
            if finished:
                raise ValueError("unexpected data after LLM finish")
            delta = choice.get("delta") or {}
            if fragment := delta.get("content"):
                text.append(fragment)
                on_delta(fragment)
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part["index"], {"function": {"name": "", "arguments": ""}})
                if part.get("id"):
                    call["id"] = part["id"]
                function = part.get("function") or {}
                for key in ("name", "arguments"):
                    call["function"][key] += function.get(key) or ""
            if reason := choice.get("finish_reason"):
                if calls and reason not in {"tool_calls", "stop"}:
                    raise RuntimeError("incomplete streamed tool call")
                finished = True
    if not finished:
        raise RuntimeError("incomplete LLM stream")
    message = {"content": "".join(text), "tool_calls": [calls[i] for i in sorted(calls)]}
    return {"choices": [{"message": message}], "usage": usage}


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
        *,
        on_delta: Callable[[str], None] | None = None,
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

        if on_delta is not None:
            payload.update(stream=True, stream_options={"include_usage": True})
        try:
            async with (
                nullcontext(self._http_client) if self._http_client is not None else httpx.AsyncClient() as client
            ):
                async with client.stream(
                    "POST", url, json=payload, headers=headers, timeout=self._timeout_sec
                ) as response:
                    if not response.is_success:
                        await response.aread()
                        response.raise_for_status()
                    if on_delta is not None and "text/event-stream" in response.headers.get("content-type", ""):
                        raw = await _read_stream(response, on_delta)
                    else:
                        # Some compatible servers ignore stream=true and return a single completion.
                        await response.aread()
                        raw = response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"LLM returned HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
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
