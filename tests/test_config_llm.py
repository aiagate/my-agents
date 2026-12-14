"""Tests for environment settings and the OpenAI-compatible chat client."""

from pathlib import Path

import pytest

from my_agents.config import Settings, load_settings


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
    assert load_settings(env={"OBSIDIAN_VAULT_PATH": str(inside), "DEV_DUMMY_VAULT": "1"}).obsidian_vault_path == inside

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


@pytest.mark.anyio
async def test_openai_provider_streams_tool_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from functools import partial

    import httpx2
    from openai import AsyncOpenAI

    from my_agents.main import create_app

    requests = []

    def provider(request):
        assert str(request.url) == "http://llm.local/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer dummy"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["stream"] and payload["model"] == "test-model"
        if len(requests) == 1:
            assert "schedule_task" in {tool["function"]["name"] for tool in payload["tools"]}
            args = json.dumps({"task": {"job_id": "morning", "hour": 8, "prompt": "today"}})
            deltas = [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "type": "function",
                            "id": "create",
                            "function": {"name": "schedule_task", "arguments": args[:12]},
                        }
                    ],
                },
                {"tool_calls": [{"index": 0, "function": {"arguments": args[12:]}}]},
            ]
            finish = "tool_calls"
        else:
            result = payload["messages"][-1]
            assert result["role"] == "tool" and result["tool_call_id"] == "create"
            assert json.loads(result["content"])["created"]
            deltas = [{"role": "assistant", "content": "登録"}, {"content": "しました"}]
            finish = "stop"
        chunks = [
            {
                "id": "test",
                "created": 123,
                "object": "chat.completion.chunk",
                "model": "test-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else finish}],
            }
            for delta in [*deltas, {}]
        ]
        stream = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(provider))
    monkeypatch.setattr("my_agents.llm.AsyncOpenAI", partial(AsyncOpenAI, http_client=http))
    settings = Settings(
        llm_base_url="http://llm.local/v1",
        llm_model="test-model",
        llm_api_key="dummy",
        workspace_path=tmp_path / "ws",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "db",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        deltas = []
        assert await app.state.session.run_turn("毎朝8時に予定をまとめて", on_delta=deltas.append) == "登録しました"
        assert deltas == ["登録", "しました"]
        assert [job.id for job in app.state.scheduler.list_jobs(builtin=False)] == ["morning"]
    assert http.is_closed and len(requests) == 2
