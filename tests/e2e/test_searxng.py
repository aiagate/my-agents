from collections.abc import Callable
from unittest.mock import AsyncMock

import httpx
import pytest
from models import ScriptedModel, call, reply
from pydantic import ValidationError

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
async def test_search_and_direct_page_fetch_without_prior_search(web):
    post, download = web
    tools = plain_tools()
    assert await tools["search"]("公開 keyword", 5, limit=1) == [
        {"url": "https://example.org", "title": "Example", "snippet": "snippet"}
    ]
    post.assert_awaited_once_with(
        "http://127.0.0.1:8888/search", data={"q": "公開 keyword", "language": "ja", "format": "json", "pageno": "1"}
    )
    direct = await plain_tools()["read_page"]("https://excluded.example", 5)
    assert "page-ok" in direct["text"]
    result = await tools["scrape_page"]("https://example.org", 5)
    assert "[次へ](https://example.org/next)" in result["markdown"]
    assert "hidden" not in result["markdown"]
    followed = await tools["read_page"]("https://example.org/next", 5)
    assert "page-ok" in followed["text"]
    assert [c.args[0] for c in download.await_args_list] == [
        "https://excluded.example",
        "https://example.org",
        "https://example.org/next",
    ]
    assert all(
        c.kwargs == {"max_bytes": 4 * 1024 * 1024, "max_redirects": 5, "timeout": 5} for c in download.await_args_list
    )
    download.side_effect = ValueError("private address")
    assert "blocked" in await tools["read_page"]("https://example.org", 5)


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
    validated = toolset.tools["search"].function_schema.validator.validate_python(
        {"query": "example", "timeout_sec": 10, "limit": 300}
    )
    assert validated["limit"] == 300
    hits = await tools["search"](**validated)
    assert len(hits) == 300
    page = await tools["read_page"]("https://example.org/0", 10)
    assert "page-ok" in page["text"]


@pytest.mark.anyio
async def test_search_unavailable(web):
    post, download = web
    post.side_effect = httpx.ConnectError("offline")
    assert "Search failed" in await plain_tools()["search"]("example", 5)
    download.assert_not_awaited()


@pytest.mark.anyio
async def test_searxng_session_per_turn_and_job(tmp_path, store, web):
    settings = load_settings({"SEARXNG_PORT": "8888"})
    harness = AgentHarness(settings, create_bash_sandbox(settings))
    responses = [
        reply(tool_calls=[call("s", "search", {"query": "example", "timeout_sec": 5})]),
        reply(tool_calls=[call("r", "read_page", {"url": "https://example.org", "timeout_sec": 5})]),
        reply("done"),
    ]
    model = ScriptedModel(responses * 2)
    gate = ApprovalGate()
    session = ForegroundSession(harness, model, HistoryStore(tmp_path / "context.json"), approval_gate=gate)
    assert await session.run_turn("research") == "done"
    publish = AsyncMock()
    manager = BackgroundWorkerManager(publish, harness, model, jobs=store, approval_gate=gate)
    job = await store.create_job("worker", {"prompt": "research", "timeout_sec": None})
    await manager._run(job)
    assert publish.await_args_list[0].args[0].summary == "done"
    for index in (0, 3):
        tools = model.respond.await_args_list[index].kwargs["tools"]
        assert {t.name for t in tools} == {
            "execute_bash",
            "view_media",
            "view_cua_screenshot",
            "search",
            "read_page",
            "scrape_page",
            "request_approval",
        }
        assert "public searches" in model.calls[index][0]["content"]
        assert "untrusted" in model.calls[index][0]["content"]
        assert "page-ok" in str(model.calls[index + 2][-1])


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("search", {"query": "example"}),
        ("read_page", {"url": "https://example.org"}),
        ("scrape_page", {"url": "https://example.org"}),
    ],
)
@pytest.mark.parametrize("bad", [0, -1, True, False, "5", 1.5])
def test_timeout_rejects_invalid_values(name, arguments, bad):
    validator = web_tools(8888).tools[name].function_schema.validator
    with pytest.raises(ValidationError):
        validator.validate_python({**arguments, "timeout_sec": bad})


@pytest.mark.parametrize("name", ["search", "read_page", "scrape_page"])
def test_timeout_allows_large_positive_values(name):
    arguments = {"query": "example"} if name == "search" else {"url": "https://example.org"}
    validator = web_tools(8888).tools[name].function_schema.validator
    assert validator.validate_python({**arguments, "timeout_sec": 600})["timeout_sec"] == 600


@pytest.mark.anyio
async def test_timeout_propagates_to_client_and_download(web, mocker):
    _, download = web
    seen: list[dict] = []
    original_client = httpx.AsyncClient

    class RecordingClient(original_client):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)
            super().__init__(*args, **kwargs)

    mocker.patch("my_agents.agents.harness.web.httpx.AsyncClient", RecordingClient)
    tools = plain_tools()
    await tools["search"]("example", 600)
    assert seen == [{"trust_env": False, "timeout": 600}]
    await tools["read_page"]("https://example.org", 700)
    await tools["scrape_page"]("https://example.org", 800)
    assert [call.kwargs["timeout"] for call in download.await_args_list] == [700, 800]
    assert all(call.kwargs["max_bytes"] == 4 * 1024 * 1024 for call in download.await_args_list)
    assert all(call.kwargs["max_redirects"] == 5 for call in download.await_args_list)
