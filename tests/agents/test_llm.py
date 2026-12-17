from pathlib import Path

import pytest

from my_agents.config import Settings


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
    monkeypatch.setattr("my_agents.agents.llm.AsyncOpenAI", partial(AsyncOpenAI, http_client=http))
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


@pytest.mark.anyio
async def test_chat_model_retries_transient_429_and_uses_configured_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from functools import partial

    import httpx2
    from openai import AsyncOpenAI

    from my_agents.agents.llm import chat_model
    from my_agents.main import create_app

    attempts = 0

    def provider(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx2.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "rate limited"}})
        chunks = [
            {
                "id": "test",
                "created": 123,
                "object": "chat.completion.chunk",
                "model": "test-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}],
            }
            for delta in [{"role": "assistant", "content": "recovered"}, {}]
        ]
        stream = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(provider))
    monkeypatch.setattr("my_agents.agents.llm.AsyncOpenAI", partial(AsyncOpenAI, http_client=http))
    settings = Settings(
        llm_base_url="http://llm.local/v1",
        llm_model="test-model",
        llm_api_key="dummy",
        workspace_path=tmp_path / "ws",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "db",
    )
    model = chat_model(settings)
    assert model is not None
    assert model.client.max_retries == 2
    assert model.client.timeout == 300.0
    app = create_app(settings, llm=model)
    async with app.router.lifespan_context(app):
        assert await app.state.session.run_turn("hello") == "recovered"
    await model.client.close()
    assert attempts == 2


@pytest.mark.anyio
async def test_chat_model_with_name_shares_provider_and_client() -> None:
    from my_agents.agents.llm import chat_model, chat_model_with_name

    settings = Settings(
        llm_base_url="http://llm.local/v1",
        llm_model="base-model",
        llm_api_key="dummy",
    )
    base = chat_model(settings)
    assert base is not None
    clone = chat_model_with_name(base, "other-model")

    assert clone.model_name == "other-model"
    assert clone.client is base.client
    await base.client.close()
