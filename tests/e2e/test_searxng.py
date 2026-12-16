from collections.abc import Callable
from unittest.mock import AsyncMock

import httpx
import pytest
from models import ScriptedModel, call, reply

from my_agents.agents.conversation import ForegroundSession, HistoryStore
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.web import web_tools
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.config import load_settings
from my_agents.execution.approval import ApprovalGate
from my_agents.execution.sandbox.bash import create_bash_sandbox


@pytest.fixture
def web(mocker):
    post = mocker.patch.object(
        httpx.AsyncClient,
        "post",
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "http://127.0.0.1:8888/search"),
            json={
                "results": [
                    {"url": "https://example.org", "title": "Example", "content": "snippet"},
                    {"url": "https://excluded.example"},
                ]
            },
        ),
    )
    download = mocker.patch(
        "my_agents.agents.harness.web.safe_download",
        return_value=httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text='<main>page-ok<a href="/next">次へ</a><script>hidden</script></main>',
        ),
    )
    return post, download


def plain_tools() -> dict[str, Callable]:
    return {name: tool.function for name, tool in web_tools(8888).tools.items()}


@pytest.mark.anyio
async def test_only_returned_urls_in_current_run(web):
    post, download = web
    tools = plain_tools()
    assert await tools["search"]("公開 keyword", limit=1) == [
        {"url": "https://example.org", "title": "Example", "snippet": "snippet"}
    ]
    post.assert_awaited_once_with(
        "http://127.0.0.1:8888/search", data={"q": "公開 keyword", "language": "ja", "format": "json", "pageno": "1"}
    )
    for name in ("read_page", "scrape_page"):
        await tools[name]("https://excluded.example")
        await plain_tools()[name]("https://example.org")
    download.assert_not_awaited()
    result = await tools["scrape_page"]("https://example.org")
    assert "[次へ](https://example.org/next)" in result["markdown"]
    assert "hidden" not in result["markdown"]
    await tools["read_page"]("https://example.org/next")
    download.assert_awaited_once_with("https://example.org", max_bytes=4 * 1024 * 1024, max_redirects=5)
    download.side_effect = ValueError("private address")
    assert "blocked" in await tools["read_page"]("https://example.org")


@pytest.mark.anyio
async def test_many_results_stay_readable_and_large_limit_is_valid(web):
    post, _ = web
    results = [{"url": f"https://example.org/{i}", "title": f"Item {i}"} for i in range(300)]
    post.return_value = httpx.Response(
        200,
        request=httpx.Request("POST", "http://127.0.0.1:8888/search"),
        json={"results": results},
    )
    toolset = web_tools(8888)
    tools: dict[str, Callable] = {name: tool.function for name, tool in toolset.tools.items()}
    validated = toolset.tools["search"].function_schema.validator.validate_python({"query": "example", "limit": 300})
    assert validated["limit"] == 300
    hits = await tools["search"](**validated)
    assert len(hits) == 300
    page = await tools["read_page"]("https://example.org/0")
    assert "page-ok" in page["text"]


@pytest.mark.anyio
async def test_search_unavailable(web):
    post, download = web
    post.side_effect = httpx.ConnectError("offline")
    assert "Search failed" in await plain_tools()["search"]("example")
    download.assert_not_awaited()


@pytest.mark.anyio
async def test_searxng_session_per_turn_and_job(tmp_path, store, web):
    settings = load_settings({"SEARXNG_PORT": "8888"})
    harness = AgentHarness(settings, create_bash_sandbox(settings))
    responses = [
        reply(tool_calls=[call("s", "search", {"query": "example"})]),
        reply(tool_calls=[call("r", "read_page", {"url": "https://example.org"})]),
        reply("done"),
    ]
    model = ScriptedModel(responses * 2)
    gate = ApprovalGate(AsyncMock())
    session = ForegroundSession(harness, model, HistoryStore(tmp_path / "history.json"), approval_gate=gate)
    assert await session.run_turn("research") == "done"
    publish = AsyncMock()
    manager = BackgroundWorkerManager(publish, harness, model, jobs=store, approval_gate=gate)
    job = await store.create_job("worker", "general", {"prompt": "research", "timeout_sec": None})
    await manager._run(job)
    assert publish.await_args_list[0].args[0].summary == "done"
    for index in (0, 3):
        tools = model.respond.await_args_list[index].kwargs["tools"]
        assert {t.name for t in tools} == {"execute_bash", "search", "read_page", "scrape_page", "request_approval"}
        assert "public searches" in model.calls[index][0]["content"]
        assert "untrusted" in model.calls[index][0]["content"]
        assert "page-ok" in str(model.calls[index + 2][-1])
