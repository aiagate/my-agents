"""Opt-in model evaluation: uv run --env-file .env pytest -q -s evals/conversation.py

One provider request per case. Inspect the printed replies for accuracy and tone.
Only synthetic inputs are sent. Model-suggested tools are never executed.
"""

from pathlib import Path

import pytest
from pydantic_ai.models.function import FunctionModel

from my_agents.agents.llm import chat_model
from my_agents.config import Settings, load_settings
from my_agents.main import create_app


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("question", "memory", "prior_turn", "expected"),
    [
        ("記憶残ってる？", "次の旅行先は函館。", "", "函館"),
        ("記憶残ってる？", "# Memory", "", None),
        ("昨日何を話したっけ？", "", "昨日は陶芸の体験教室を予約したよ。", "陶芸"),
        ("先月話したPCの候補を全部調べて", "", "", "dispatch_worker"),
        ("最近のAIニュースを複数の情報源から調べてまとめて", "", "", "dispatch_worker"),
        ("おはよう", "", "", ""),
    ],
    ids=["known-memory", "empty-index", "recent-history", "archive-search", "news-research", "greeting"],
)
async def test_first_response(
    tmp_path: Path, question: str, memory: str, prior_turn: str, expected: str | None
) -> None:
    # Only a fixed placeholder reaches the agent. Never execute the evaluated response.
    captured = []

    async def capture(messages, info):
        captured.append((messages, info.model_settings, info.model_request_parameters))
        yield "captured"

    settings = Settings(
        db_path=tmp_path / "eval.db", workspace_path=tmp_path / "workspace", obsidian_vault_path=tmp_path / "vault"
    )
    session = create_app(settings, llm=FunctionModel(stream_function=capture), enable_scheduler=False).state.session
    if memory:
        session.vault.ensure_initialized()
        (session.vault.root / "MEMORY.md").write_text(memory, encoding="utf-8")
    if prior_turn:
        session.history.save([{"role": "user", "content": prior_turn}, {"role": "assistant", "content": "いいね。"}])
    await session.run_turn(question)
    client = chat_model(load_settings())
    assert client is not None
    async with client.client:
        response = await client.request(*captured[0])
    tools = [call.tool_name for call in response.tool_calls]
    print(question, response.text, tools)
    if tools:
        # An empty index permits a deeper search, but should not block the conversation.
        assert expected in (None, "dispatch_worker")
        assert set(tools) == {"dispatch_worker"}
        return
    assert expected != "dispatch_worker"
    assert response.text and response.text.strip()
    if expected:
        assert expected in response.text
