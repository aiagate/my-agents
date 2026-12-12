"""Opt-in model evaluation: uv run --env-file .env pytest -q -s evals/conversation.py

One provider request per case. Inspect the printed replies for accuracy and tone.
Only synthetic inputs are sent. Model-suggested tools are never executed.
"""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from my_agents.config import Settings, load_settings
from my_agents.llm import LLMClient, LLMResponse, OpenAICompatibleLLMClient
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
    # Capture exactly the prompt and tool schemas used by a foreground turn.
    capture = AsyncMock(spec=LLMClient)
    capture.chat.return_value = LLMResponse("ok", ())
    settings = Settings(
        db_path=tmp_path / "eval.db", workspace_path=tmp_path / "workspace", obsidian_vault_path=tmp_path / "vault"
    )
    session = create_app(settings, llm=capture, enable_scheduler=False).state.session
    if memory:
        session.vault.ensure_initialized()
        (session.vault.root / "MEMORY.md").write_text(memory, encoding="utf-8")
    if prior_turn:
        session.history.save([{"role": "user", "content": prior_turn}, {"role": "assistant", "content": "いいね。"}])
    await session.run_turn(question)
    request = capture.chat.await_args
    client = OpenAICompatibleLLMClient(load_settings())
    reply = await client.chat(*request.args, **request.kwargs, on_delta=lambda _: None)
    tools = [call.name for call in reply.tool_calls]
    print(question, reply.content, tools)
    if tools:
        # An empty index permits a deeper search, but should not block the conversation.
        assert expected in (None, "dispatch_worker")
        assert set(tools) == {"dispatch_worker"}
        return
    assert expected != "dispatch_worker"
    assert reply.content.strip()
    if expected:
        assert expected in reply.content
