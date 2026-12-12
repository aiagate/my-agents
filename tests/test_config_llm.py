"""Tests for environment settings and the OpenAI-compatible chat client."""

import json
from pathlib import Path

import httpx
import pytest

from my_agents.config import Settings, load_settings
from my_agents.llm import OpenAICompatibleLLMClient


def test_defaults() -> None:
    settings = load_settings(env={})

    assert settings.llm_base_url == ""
    assert settings.llm_model == ""
    assert settings.workspace_path == Path("data/workspace")
    assert settings.obsidian_vault_path == Path.home() / ".my-agents" / "vault"
    assert settings.cua_auto_approve is True


def test_env_overrides_and_coercion() -> None:
    settings = load_settings(
        env={
            "LLM_BASE_URL": "http://llm.local/v1",
            "LLM_MODEL": "big",
            "LIGHT_LLM_MODEL": "small",
            "WORKSPACE_PATH": "/tmp/ws",
            "PORT": "9000",
            "CUA_AUTO_APPROVE": "false",
        }
    )

    assert settings.llm_base_url == "http://llm.local/v1"
    assert settings.llm_model == "big"
    assert settings.workspace_path == Path("/tmp/ws")
    assert settings.port == 9000
    assert settings.cua_auto_approve is False


def test_arbitrary_paths_are_allowed(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    settings = load_settings(
        env={
            "WORKSPACE_PATH": str(workspace),
            "OBSIDIAN_VAULT_PATH": str(workspace / "vault"),
        }
    )
    assert settings.workspace_path == workspace
    assert settings.obsidian_vault_path == workspace / "vault"

    # Repository-relative and parent paths are not rejected either.
    assert load_settings(env={"WORKSPACE_PATH": "data/workspace"}).workspace_path == Path("data/workspace")
    nested = load_settings(env={"WORKSPACE_PATH": str(workspace / "a" / "b")})
    assert nested.workspace_path.parent.parent == workspace


def test_effective_light_model() -> None:
    assert load_settings(env={"LLM_MODEL": "big"}).effective_light_model == "big"
    assert load_settings(env={"LLM_MODEL": "big", "LIGHT_LLM_MODEL": "small"}).effective_light_model == "small"


def _client(settings: Settings, handler: httpx.MockTransport) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(settings, http_client=httpx.AsyncClient(transport=handler))


def _settings(**overrides: str) -> Settings:
    env = {"LLM_BASE_URL": "http://llm.local/v1", "LLM_MODEL": "model"} | overrides
    return load_settings(env=env)


@pytest.mark.anyio
async def test_chat_returns_text_and_usage() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            },
        )

    response = await _client(_settings(), httpx.MockTransport(handler)).chat([{"role": "user", "content": "hi"}])

    assert response.content == "hello"
    assert response.tool_calls == ()
    assert (response.prompt_tokens, response.completion_tokens, response.total_tokens) == (3, 4, 7)
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["body"] == {"model": "model", "messages": [{"role": "user", "content": "hi"}]}
    assert seen["auth"] == "Bearer "


@pytest.mark.anyio
async def test_chat_parses_tool_calls_and_model_override() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {"id": "call-1", "function": {"name": "run", "arguments": '{"cmd": "ls"}'}},
                                {"function": {"name": "stop", "arguments": ""}},
                            ],
                        }
                    }
                ]
            },
        )

    tools = [{"type": "function", "function": {"name": "run"}}]
    response = await _client(_settings(), httpx.MockTransport(handler)).chat(
        [{"role": "user", "content": "go"}], tools=tools, response_format={"type": "json_object"}, model="other"
    )

    assert seen["body"] == {
        "model": "other",
        "messages": [{"role": "user", "content": "go"}],
        "tools": tools,
        "response_format": {"type": "json_object"},
    }
    assert response.content == ""
    assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
        ("call-1", "run", {"cmd": "ls"}),
        ("1", "stop", {}),
    ]
    assert (response.prompt_tokens, response.completion_tokens, response.total_tokens) == (0, 0, 0)


@pytest.mark.anyio
@pytest.mark.parametrize("env", [{"LLM_BASE_URL": ""}, {"LLM_MODEL": ""}])
async def test_chat_requires_configuration(env: dict[str, str]) -> None:
    client = _client(_settings(**env), httpx.MockTransport(lambda request: httpx.Response(200, json={})))

    with pytest.raises(RuntimeError):
        await client.chat([{"role": "user", "content": "hi"}])


@pytest.mark.anyio
async def test_chat_rejects_malformed_response() -> None:
    client = _client(
        _settings(), httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": []}))
    )

    with pytest.raises(ValueError):
        await client.chat([{"role": "user", "content": "hi"}])


@pytest.mark.anyio
async def test_chat_error_body_is_not_truncated() -> None:
    body = "detail:" + "x" * 5000

    client = _client(_settings(), httpx.MockTransport(lambda request: httpx.Response(500, text=body)))

    with pytest.raises(RuntimeError) as excinfo:
        await client.chat([{"role": "user", "content": "hi"}])
    assert "500" in str(excinfo.value)
    assert body in str(excinfo.value)
