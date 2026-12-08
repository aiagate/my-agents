"""OpenAI-compatible chat client. Failures are Err values, never exceptions."""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from my_agents.config import Settings
from my_agents.result import AppError, Err, Ok, Result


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
    ) -> Result[LLMResponse, AppError]: ...


class OpenAICompatibleLLMClient:
    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 120.0,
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
    ) -> Result[LLMResponse, AppError]:
        model_name = model or self._settings.llm_model
        if not self._settings.llm_base_url.strip():
            return Err(AppError("llm_not_configured", "LLM_BASE_URL is not set"))
        if not model_name.strip():
            return Err(AppError("llm_not_configured", "LLM_MODEL is not set"))

        payload: dict[str, Any] = {"model": model_name, "messages": messages}
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = response_format
        url = f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.llm_api_key}"}

        try:
            response = await self._post(url, payload, headers)
            response.raise_for_status()
        except httpx.TimeoutException:
            return Err(AppError("llm_timeout", "LLM request timed out"))
        except httpx.HTTPStatusError as exc:
            return Err(
                AppError(
                    "llm_http_error",
                    f"LLM returned HTTP {exc.response.status_code}",
                    exc.response.text[:500],
                )
            )
        except httpx.HTTPError as exc:
            return Err(AppError("llm_transport_error", "LLM request failed", str(exc)))
        except ValueError as exc:
            # httpx raises ValueError for a malformed URL on some versions.
            return Err(
                AppError("llm_invalid_url", "LLM_BASE_URL is not a valid URL", str(exc))
            )
        try:
            data = response.json()
        except ValueError as exc:
            return Err(
                AppError("llm_invalid_json", "LLM response was not JSON", str(exc))
            )
        return _parse_response(data)

    async def _post(
        self, url: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(url, json=payload, headers=headers)
        async with httpx.AsyncClient(timeout=self._timeout_sec) as client:
            return await client.post(url, json=payload, headers=headers)


def _token_count(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _parse_tool_call(raw: Any, index: int) -> Result[ToolCall, AppError]:
    if not isinstance(raw, dict):
        return Err(
            AppError("llm_invalid_tool_call", f"tool_calls[{index}] is not an object")
        )
    function = raw.get("function")
    if not isinstance(function, dict):
        return Err(
            AppError(
                "llm_invalid_tool_call", f"tool_calls[{index}].function is missing"
            )
        )
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return Err(
            AppError(
                "llm_invalid_tool_call", f"tool_calls[{index}].function.name is missing"
            )
        )
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return Err(
                AppError(
                    "llm_invalid_tool_call",
                    f"{name} arguments are not valid JSON",
                    str(exc),
                )
            )
    else:
        decoded = arguments
    if not isinstance(decoded, dict):
        return Err(
            AppError("llm_invalid_tool_call", f"{name} arguments are not a JSON object")
        )
    call_id = raw.get("id")
    return Ok(
        ToolCall(
            id=call_id if isinstance(call_id, str) else str(index),
            name=name,
            arguments=decoded,
        )
    )


def _parse_response(data: Any) -> Result[LLMResponse, AppError]:
    if not isinstance(data, dict):
        return Err(AppError("llm_invalid_response", "Response is not a JSON object"))
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return Err(AppError("llm_invalid_response", "Response has no choices"))
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        return Err(AppError("llm_invalid_response", "Response has no message"))

    raw_content = message.get("content")
    content = raw_content if isinstance(raw_content, str) else ""

    raw_calls = message.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        return Err(AppError("llm_invalid_response", "tool_calls is not a list"))
    tool_calls: list[ToolCall] = []
    for index, raw_call in enumerate(raw_calls or []):
        parsed = _parse_tool_call(raw_call, index)
        if isinstance(parsed, Err):
            return parsed
        tool_calls.append(parsed.value)

    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    return Ok(
        LLMResponse(
            content=content,
            tool_calls=tuple(tool_calls),
            prompt_tokens=_token_count(usage, "prompt_tokens"),
            completion_tokens=_token_count(usage, "completion_tokens"),
            total_tokens=_token_count(usage, "total_tokens"),
            raw=data,
        )
    )
