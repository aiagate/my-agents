import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_agents.config import Settings, load_settings
from my_agents.llm import LLMResponse, OpenAICompatibleLLMClient
from my_agents.result import AppError, Err, Ok, Result, unwrap_or


def test_ok_and_err_flags() -> None:
    ok = Ok(1)
    err = Err(AppError("boom", "failed"))

    assert ok.is_ok()
    assert not ok.is_err()
    assert err.is_err()
    assert not err.is_ok()
    assert unwrap_or(ok, 0) == 1
    assert unwrap_or(err, 0) == 0


def test_result_alias_accepts_both_variants() -> None:
    results: list[Result[int, AppError]] = [Ok(1), Err(AppError("boom", "failed"))]

    assert [result.is_ok() for result in results] == [True, False]


def test_load_settings_defaults(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Ok)
    settings = result.value
    assert settings.llm_base_url == ""
    assert settings.llm_model == ""
    assert settings.effective_light_model == ""
    vault = settings.obsidian_vault_path.resolve()
    assert vault == Path.home() / ".my-agents" / "vault"
    assert vault != repo_root
    assert not vault.is_relative_to(repo_root)
    assert settings.workspace_path == tmp_path / "data" / "workspace"
    assert settings.db_path == tmp_path / "data" / "my_agents.db"
    assert settings.sandbox_mode == "gvisor"
    assert settings.max_context_tokens == 128000
    assert settings.max_bash_timeout_sec == 600
    assert settings.heartbeat_interval_sec == 300
    assert settings.consolidation_hour == 3
    assert settings.voice_avatar_format == "live2d"


@pytest.mark.parametrize("inside", ["root", "child"])
def test_load_settings_rejects_vault_inside_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, inside: str
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    vault = repo_root if inside == "root" else repo_root / "data" / "vault"
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vault))

    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Err)
    assert result.error.code == "invalid_config"
    assert (
        result.error.message == "OBSIDIAN_VAULT_PATH must point outside the repository"
    )


def test_load_settings_reads_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("LLM_MODEL", "primary")
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "4096")
    monkeypatch.setenv("SANDBOX_MODE", "local_dev")
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "custom-vault"))

    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Ok)
    settings = result.value
    assert settings.llm_base_url == "https://llm.test/v1"
    assert settings.llm_model == "primary"
    assert settings.light_llm_model == "primary"
    assert settings.effective_light_model == "primary"
    assert settings.max_context_tokens == 4096
    assert settings.sandbox_mode == "local_dev"
    assert settings.obsidian_vault_path == tmp_path / "custom-vault"


def test_load_settings_reads_apple_container_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SANDBOX_MODE", "apple_container")
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "custom-vault"))

    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Ok)
    assert result.value.sandbox_mode == "apple_container"


def test_load_settings_keeps_explicit_light_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_MODEL", "primary")
    monkeypatch.setenv("LIGHT_LLM_MODEL", "small")

    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Ok)
    assert result.value.effective_light_model == "small"


def test_dotenv_is_loaded_but_environment_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=from-dotenv\nLLM_API_KEY=dotenv-key\nMAX_CONTEXT_TOKENS=2048\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_MODEL", "from-env")

    result = load_settings(dotenv_path=env_file)

    assert isinstance(result, Ok)
    settings = result.value
    assert settings.llm_model == "from-env"
    assert settings.llm_api_key == "dotenv-key"
    assert settings.max_context_tokens == 2048


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("SANDBOX_MODE", "docker"),
        ("VOICE_AVATAR_FORMAT", "holo"),
        ("MAX_CONTEXT_TOKENS", "0"),
        ("MAX_CONTEXT_TOKENS", "nope"),
        ("MAX_BASH_TIMEOUT_SEC", "-1"),
        ("HEARTBEAT_INTERVAL_SEC", "0"),
        ("CONSOLIDATION_HOUR", "24"),
        ("CONSOLIDATION_HOUR", "-1"),
        ("INPUT_COST_PER_1M", "-0.1"),
        ("OUTPUT_COST_PER_1M", "free"),
    ],
)
def test_load_settings_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)

    result = load_settings(dotenv_path=tmp_path / "missing.env")

    assert isinstance(result, Err)
    assert result.error.code == "invalid_config"


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_base_url": "https://llm.test/v1",
        "llm_api_key": "test-key",
        "llm_model": "test-model",
    }
    base.update(overrides)
    return Settings(**base)


async def _run_chat(
    handler: Any,
    settings: Settings | None = None,
    **chat_kwargs: Any,
) -> tuple[Result[LLMResponse, AppError], httpx.Request | None]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(record)
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatibleLLMClient(settings or _settings(), http_client=http)
        result = await client.chat([{"role": "user", "content": "hi"}], **chat_kwargs)
    return result, requests[0] if requests else None


@pytest.mark.anyio
async def test_chat_parses_content_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            },
        )

    result, _ = await _run_chat(handler)

    assert isinstance(result, Ok)
    response = result.value
    assert response.content == "hello"
    assert response.tool_calls == ()
    assert response.total_tokens == 5


@pytest.mark.anyio
async def test_chat_parses_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "execute_bash",
                                        "arguments": json.dumps(
                                            {"command": "ls", "timeout_sec": 30}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    result, _ = await _run_chat(handler)

    assert isinstance(result, Ok)
    [tool_call] = result.value.tool_calls
    assert tool_call.id == "call_1"
    assert tool_call.name == "execute_bash"
    assert tool_call.arguments == {"command": "ls", "timeout_sec": 30}


@pytest.mark.anyio
async def test_chat_sends_tools_response_format_and_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    tools = [{"type": "function", "function": {"name": "execute_bash"}}]
    result, request = await _run_chat(
        handler,
        tools=tools,
        response_format={"type": "json_object"},
        model="alt-model",
    )

    assert isinstance(result, Ok)
    assert request is not None
    body = json.loads(request.content)
    assert body["model"] == "alt-model"
    assert body["tools"] == tools
    assert body["response_format"] == {"type": "json_object"}


@pytest.mark.anyio
async def test_chat_returns_err_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    result, _ = await _run_chat(handler)

    assert isinstance(result, Err)
    assert result.error.code == "llm_http_error"


@pytest.mark.anyio
async def test_chat_returns_err_on_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    result, _ = await _run_chat(handler)

    assert isinstance(result, Err)
    assert result.error.code == "llm_invalid_json"


@pytest.mark.anyio
async def test_chat_returns_err_on_malformed_tool_arguments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "execute_bash",
                                        "arguments": "{not json",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
        )

    result, _ = await _run_chat(handler)

    assert isinstance(result, Err)
    assert result.error.code == "llm_invalid_tool_call"


@pytest.mark.anyio
async def test_chat_returns_err_on_missing_choices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    result, _ = await _run_chat(handler)

    assert isinstance(result, Err)
    assert result.error.code == "llm_invalid_response"


@pytest.mark.anyio
async def test_chat_returns_err_on_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    result, _ = await _run_chat(handler)

    assert isinstance(result, Err)
    assert result.error.code == "llm_timeout"


@pytest.mark.anyio
async def test_chat_returns_err_on_invalid_base_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})

    result, _ = await _run_chat(handler, settings=_settings(llm_base_url="://bad"))

    assert isinstance(result, Err)
    assert result.error.code == "llm_invalid_url"


@pytest.mark.anyio
async def test_chat_returns_err_when_not_configured() -> None:
    client = OpenAICompatibleLLMClient(Settings())

    result = await client.chat([{"role": "user", "content": "hi"}])

    assert isinstance(result, Err)
    assert result.error.code == "llm_not_configured"
