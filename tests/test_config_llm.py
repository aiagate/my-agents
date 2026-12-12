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
    assert settings.sandbox_mode == "gvisor"
    assert settings.docker_image == "python:3.13-slim"
    assert settings.cua_skip_confirmation is False
    assert settings.dev_allow_insecure_host_origin is False


def test_sandbox_mode_and_image_overrides() -> None:
    for mode in ("gvisor", "apple_container", "local_dev"):
        assert load_settings(env={"SANDBOX_MODE": mode}).sandbox_mode == mode
    assert load_settings(env={"DOCKER_IMAGE": "python:3.12-slim"}).docker_image == "python:3.12-slim"

    with pytest.raises(ValueError):
        load_settings(env={"SANDBOX_MODE": "docker"})


def test_disposable_defaults_to_local_dev_without_external_accounts() -> None:
    settings = load_settings(env={"DEV_DISPOSABLE": "1"})

    assert settings.sandbox_mode == "local_dev"
    assert settings.dev_no_external_accounts is False
    # Disposable alone is not enough to skip CUA confirmation.
    assert settings.cua_skip_confirmation is False
    # An explicit mode still wins over the disposable default.
    assert load_settings(env={"DEV_DISPOSABLE": "1", "SANDBOX_MODE": "gvisor"}).sandbox_mode == "gvisor"
    assert Settings(dev_disposable=True).sandbox_mode == "local_dev"
    assert Settings(dev_disposable=True, sandbox_mode="gvisor").sandbox_mode == "gvisor"


def test_cua_skip_confirmation_needs_both_dev_flags() -> None:
    assert load_settings(env={"DEV_NO_EXTERNAL_ACCOUNTS": "1"}).cua_skip_confirmation is False
    settings = load_settings(env={"DEV_DISPOSABLE": "1", "DEV_NO_EXTERNAL_ACCOUNTS": "true"})

    assert settings.cua_skip_confirmation is True


def test_repo_vault_requires_dummy_vault_flag() -> None:
    inside = Path(__file__).resolve().parents[1] / "data" / "vault"

    with pytest.raises(ValueError):
        load_settings(env={"OBSIDIAN_VAULT_PATH": str(inside)})
    assert load_settings(
        env={"OBSIDIAN_VAULT_PATH": str(inside), "DEV_DUMMY_VAULT": "1"}
    ).obsidian_vault_path == inside

    # The guard is enforced by the model itself, not just load_settings.
    with pytest.raises(ValueError):
        Settings(obsidian_vault_path=inside)
    assert Settings(obsidian_vault_path=inside, dev_dummy_vault=True).obsidian_vault_path == inside
    assert Settings().obsidian_vault_path == Path.home() / ".my-agents" / "vault"


def test_env_overrides_and_coercion() -> None:
    settings = load_settings(
        env={
            "LLM_BASE_URL": "http://llm.local/v1",
            "LLM_MODEL": "big",
            "LIGHT_LLM_MODEL": "small",
            "WORKSPACE_PATH": "/tmp/ws",
            "PORT": "9000",
            "DEV_ALLOW_INSECURE_HOST_ORIGIN": "true",
        }
    )

    assert settings.llm_base_url == "http://llm.local/v1"
    assert settings.llm_model == "big"
    assert settings.workspace_path == Path("/tmp/ws")
    assert settings.port == 9000
    assert settings.dev_allow_insecure_host_origin is True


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


@pytest.mark.anyio
async def test_stream_emits_text_before_finish_and_assembles_tools_and_usage() -> None:
    deltas: list[str] = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b': comment\n\ndata: {"choices":[{"delta":{"content":"hi "}}]}\n\n'
            assert deltas == ["hi "]
            first = [
                {"index": 0, "id": "a", "function": {"name": "run", "arguments": '{"cmd":'}},
                {"index": 1, "id": "b", "function": {"name": "other", "arguments": "{}"}},
            ]
            last = [{"index": 0, "function": {"arguments": '"ls"}'}}]
            for delta in ({"content": "there", "tool_calls": first}, {"tool_calls": last}):
                yield f'data: {json.dumps({"choices": [{"delta": delta}]})}\n\n'.encode()
            yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            yield b'data: {"choices":[],"usage":{"total_tokens":12}}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] and payload["stream_options"]["include_usage"]
        return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=Stream())

    response = await _client(_settings(), httpx.MockTransport(handler)).chat([], on_delta=deltas.append)
    assert deltas == ["hi ", "there"]
    assert response.content == "hi there"
    assert response.total_tokens == 12
    assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
        ("a", "run", {"cmd": "ls"}),
        ("b", "other", {}),
    ]


@pytest.mark.anyio
async def test_stream_rejects_truncated_tool_call() -> None:
    delta = {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "run", "arguments": "{}"}}]}
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f'data: {json.dumps({"choices": [{"delta": delta}]})}\n\n',
    )
    client = _client(_settings(), httpx.MockTransport(lambda _: response))
    with pytest.raises(RuntimeError, match="incomplete"):
        await client.chat([], on_delta=lambda _: None)


@pytest.mark.anyio
async def test_stream_handles_nonstreaming_provider_without_retry() -> None:
    response = httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})
    client = _client(_settings(), httpx.MockTransport(lambda _: response))
    deltas: list[str] = []
    reply = await client.chat([], on_delta=deltas.append)
    assert reply.content == "done"
    assert not deltas
