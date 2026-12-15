import asyncio
from unittest.mock import AsyncMock

import pytest
from mcp.types import Tool
from pydantic_ai import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import BinaryImage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.execution import CuaAction
from my_agents.execution.browser import _TOOLS, Browser, Declined, _process, _Tab, _transport, check_url


def test_driver_has_no_inherited_profile_grant(monkeypatch):
    monkeypatch.setenv("CUA_DRIVER_PERMISSION_MODE", "unrestricted")
    transport = _transport("/driver")
    assert transport.command == "/usr/bin/env"
    assert transport.args[0] == "-i"
    assert "CUA_DRIVER_PERMISSION_MODE=standard" in transport.args
    assert transport.args[-2:] == ["/driver", "mcp"]


def test_all_six_browser_tools_only():
    assert _TOOLS == {
        "get_browser_state",
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_select",
        "browser_pointer",
    }


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/x",
        "javascript:alert(1)",
        "https://a:b@example.org",
        "https://example.org/?token=xxx",
        "https://example.org/?api_key=secret",
        "https://example.org/#access_token=xxx",
        "http://localhost:8000/api/approvals",
        "http://127.1:8000/pwa/",
        "http://%6cocalhost:8000/",
        "https://myapp.example/pwa/",
    ],
)
def test_unsafe_url_rejected(url):
    with pytest.raises(RuntimeError):
        check_url(url, {"localhost", "127.0.0.1", "myapp.example"}, 8000)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:9012/",
        "http://[::1]/",
        "https://10.0.0.1/",
        "https://intranet/",
        "https://example.org/docs/token?q=token&id=1234567890",
        "https://example.org/search?q=delete",
        "about:blank",
    ],
)
def test_normal_and_internal_urls_allowed(url):
    check_url(url, {"localhost", "127.0.0.1", "myapp.example"}, 8000)


def _state(*names, url="https://example.org/?fixture-private", roles=None, actions=None):
    refs = []
    for i, name in enumerate(names):
        refs.append(
            {
                "visibility": "in_viewport",
                "frame": "main",
                "actions": (actions[i] if actions else ["click", "type", "pointer"]),
                "role": roles[i] if roles else "button",
                "name": name,
                "ref": f"p1:{i}",
                "value": "fixture-private",
            }
        )
    return {
        "page": {"url": url, "title": "Fixture"},
        "tab_id": "tab",
        "target_id": "target",
        "screenshot": "fixture-private",
        "outline": "fixture-private",
        "refs": refs,
        "content_refs": [],
    }


def _tab(driver, gate=None, *, bound=True):
    if gate is None:
        gate = AsyncMock()
        gate.request.return_value = True
    tab = _Tab(driver, "job", gate, {"localhost"}, 8000)
    if bound:
        tab.ids = {"tab_id": "tab", "target_id": "target"}
    return tab


@pytest.mark.anyio
async def test_unowned_profile_rejected_before_window_lookup():
    driver = AsyncMock()
    driver.direct_call_tool.return_value = {"prepared_pid": 42, "action": "attached_existing_browser"}
    with pytest.raises(RuntimeError, match="driver-owned"):
        await _tab(driver, bound=False).open()
    driver.direct_call_tool.assert_awaited_once()
    name, args = driver.direct_call_tool.await_args.args
    assert name == "browser_prepare"
    assert args == {
        "session": args["session"],
        "allow_launch": True,
        "profile": {"mode": "isolated_named", "name": "my-agents-public"},
    }


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["origin", "tab", "target"])
async def test_changed_binding_never_exposed(change):
    call = AsyncMock()
    tab = _tab(call)
    state = _state("Go")
    if change == "origin":
        state["page"]["url"] = "http://localhost:8000/pwa/"
    else:
        state[f"{change}_id"] = "other"
    call.return_value = state
    with pytest.raises(RuntimeError, match="own application|dedicated tab"):
        await tab.invoke(call, "get_browser_state", {})
    call.assert_awaited_once()


@pytest.mark.anyio
async def test_binding_arguments_and_unknown_tools_rejected():
    call = AsyncMock()
    tab = _tab(call)
    for name, args in [
        ("browser_click", {"ref": "p1:0", "tab_id": "other"}),
        ("browser_click", {"ref": "p1:0", "session": "other"}),
        ("browser_pointer", {"action": "hover", "delivery_mode": "foreground"}),
        ("browser_click", {"input_route": "native"}),
        ("end_session", {}),
        ("browser_dialog", {"action": "inspect"}),
    ]:
        with pytest.raises(RuntimeError):
            await tab.invoke(call, name, args)
    call.assert_not_awaited()


@pytest.mark.anyio
async def test_read_actions_are_free_and_navigation_is_anywhere():
    tab = _tab(AsyncMock())
    url = "http://10.0.0.5/docs?q=demo"

    async def call(name, args):
        if name == "browser_navigate":
            return {"status": "ok", "url": url, "raw": "must-not-return"}
        if name == "get_browser_state":
            return _state("Go", url=url)
        return {"status": "ok", "raw": "must-not-return"}

    result = await tab.invoke(call, "browser_navigate", {"url": url})
    assert result == {"status": "ok"}
    assert tab.url == url
    view = await tab.invoke(call, "get_browser_state", {})
    assert view["page"]["url"] == "http://10.0.0.5/docs"
    assert await tab.invoke(call, "browser_pointer", {"action": "hover", "ref": "p1:0"}) == {"status": "ok"}
    assert await tab.invoke(call, "browser_pointer", {"action": "scroll", "ref": "p1:0", "delta_y": 100}) == {
        "status": "ok"
    }
    tab.gate.request.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["https://example.org/logout", "https://example.org/?action=delete", "/delete/1"])
async def test_change_like_navigation_requires_approval(url):
    tab = _tab(AsyncMock())
    url = url if url.startswith("https://") else f"https://example.org{url}"
    call = AsyncMock(return_value={"status": "ok", "url": url})
    await tab.invoke(call, "browser_navigate", {"url": url})
    tab.gate.request.assert_awaited_once()
    assert url in tab.gate.request.await_args.args[0].prompt


@pytest.mark.anyio
async def test_declined_change_like_navigation_never_reaches_driver():
    gate = AsyncMock()
    gate.request.return_value = False
    tab = _tab(AsyncMock(), gate)
    call = AsyncMock()
    with pytest.raises(Declined):
        await tab.invoke(call, "browser_navigate", {"url": "https://example.org/logout"})
    call.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("browser_click", {"ref": "p1:0"}),
        ("browser_type", {"ref": "p1:0", "text": "DEMO"}),
        ("browser_select", {"ref": "p1:0", "label": "Blue"}),
        ("browser_pointer", {"ref": "p1:0", "action": "drag", "to_x": 1, "to_y": 2}),
    ],
)
async def test_mutations_require_approval_and_denial_never_calls_driver(name, args):
    gate = AsyncMock()
    gate.request.return_value = False
    tab = _tab(AsyncMock(), gate)
    tab.refs = {"p1:0": {"ref": "p1:0", "role": "button", "name": "Go", "actions": ["click", "type", "pointer"]}}
    call = AsyncMock()
    with pytest.raises(Declined):
        await tab.invoke(call, name, args)
    call.assert_not_awaited()
    gate.request.assert_awaited_once()


@pytest.mark.anyio
async def test_repeated_actions_have_no_scope_counts_or_literal_limits():
    tab = _tab(AsyncMock())
    url = "https://example.org/"

    async def call(name, args):
        if name == "get_browser_state":
            return _state("Go", url=url)
        return {"status": "ok"}

    await tab.invoke(call, "get_browser_state", {})
    actions = [
        ("browser_type", {"ref": "p1:0", "text": "FIRST"}),
        ("browser_type", {"ref": "p1:0", "text": "SECOND"}),
        ("browser_select", {"ref": "p1:0", "label": "Green"}),
        ("browser_select", {"ref": "p1:0", "label": "Purple"}),
        ("browser_click", {"ref": "p1:0"}),
        ("browser_click", {"ref": "p1:0"}),
        ("browser_click", {"ref": "p1:0"}),
        ("browser_pointer", {"ref": "p1:0", "action": "scroll", "delta_y": 100}),
        ("browser_pointer", {"ref": "p1:0", "action": "scroll", "delta_y": 200}),
        ("browser_pointer", {"ref": "p1:0", "action": "drag", "to_x": 1, "to_y": 2}),
    ]
    for name, args in actions:
        assert await tab.invoke(call, name, args) == {"status": "ok"}
    assert tab.gate.request.await_count == 8
    summaries = [c.args[0].prompt for c in tab.gate.request.await_args_list]
    assert any("FIRST" in summary for summary in summaries)
    assert any("Green" in summary for summary in summaries)


@pytest.mark.anyio
async def test_action_does_not_require_all_elements_to_match():
    tab = _tab(AsyncMock())
    tab.url = "https://example.org/"
    tab.refs = {"p1:0": {"ref": "p1:0", "role": "button", "name": "Go", "actions": ["click", "pointer"]}}
    calls = []

    async def call(name, args):
        calls.append((name, args))
        if name == "get_browser_state":
            return {
                "page": {"url": "https://example.org/", "title": "Fixture"},
                "tab_id": "tab",
                "target_id": "target",
                "refs": [
                    {"ref": "p2:0", "role": "link", "name": "Back", "actions": ["click"]},
                    {"ref": "p2:1", "role": "button", "name": "Go", "actions": ["click", "pointer"]},
                ],
                "content_refs": [],
            }
        return {"status": "ok"}

    assert await tab.invoke(call, "browser_click", {"ref": "p1:0"}) == {"status": "ok"}
    assert [name for name, _ in calls] == ["get_browser_state", "browser_click"]
    assert calls[1][1]["ref"] == "p2:1"
    assert calls[1][1]["delivery_mode"] == "background"
    assert calls[1][1]["input_route"] == "dom_event"
    assert calls[1][1]["target_id"] == "target" and calls[1][1]["tab_id"] == "tab"


@pytest.mark.anyio
async def test_action_aborts_if_page_transitions_during_approval():
    tab = _tab(AsyncMock())
    tab.url = "https://example.org/a"
    tab.refs = {"p1:0": {"ref": "p1:0", "role": "button", "name": "Go", "actions": ["click", "pointer"]}}
    calls = []

    async def call(name, args):
        calls.append((name, args))
        return _state("Go", url="https://example.org/b")

    with pytest.raises(ModelRetry, match="changed while waiting"):
        await tab.invoke(call, "browser_click", {"ref": "p1:0"})
    assert [name for name, _ in calls] == ["get_browser_state"]
    tab.gate.request.assert_awaited_once()


@pytest.mark.anyio
async def test_snapshot_projects_minimum_fields_and_keeps_research_text():
    call = AsyncMock()
    tab = _tab(call)
    research = "Contact test@example.org price 123456 token abcdefghijklmnopqrstuvwxyz https://example.org/doc"
    state = {
        "page": {"url": "https://example.org/path?q=fixture-private#frag", "title": "Research"},
        "tab_id": "tab",
        "target_id": "target",
        "outline": "fixture-private",
        "screenshot": "fixture-private",
        "refs": [
            {
                "ref": "p1:0",
                "role": "textbox",
                "name": "Your message",
                "actions": ["type", "pointer"],
                "value": "dummy-input",
            },
            {
                "ref": "p1:1",
                "role": "combobox",
                "name": "Color",
                "actions": ["click", "pointer"],
                "value": "Blue",
            },
            {"ref": "p1:2", "role": "button", "name": "Go", "actions": ["click", "pointer"], "value": None},
        ],
        "content_refs": [
            {"ref": "p1:3", "role": "statictext", "name": research, "actions": []},
            {"ref": "p1:4", "role": "statictext", "name": "dummy-input", "actions": []},
        ],
    }
    call.return_value = state
    view = await tab.invoke(call, "get_browser_state", {})
    assert set(view) == {"page", "refs", "content_refs"}
    assert view["page"] == {"url": "https://example.org/path", "title": "Research"}
    assert "fixture-private" not in str(view)
    assert "dummy-input" not in str(view)
    assert "outline" not in view and "screenshot" not in view
    assert all(set(item) == {"ref", "role", "name", "actions"} for item in view["refs"] + view["content_refs"])
    names = {item["name"] for item in view["content_refs"]}
    assert research in names
    assert "[hidden input value]" in names


@pytest.mark.anyio
async def test_agent_decides_completion_and_research_result_is_not_filtered(mocker):
    tools = [
        Tool(
            name=name,
            input_schema={"type": "object", "properties": {}},
        )
        for name in ("get_browser_state", "browser_click")
    ]
    driver = MCPToolset(_transport("/unused"), tools=tools, process_tool_call=_process)
    research = "Contact test@example.org price 123456 token abcdefghijklmnopqrstuvwxyz"
    state = _state("Go")
    state["content_refs"] = [{"ref": "p1:9", "role": "statictext", "name": research, "actions": []}]
    mocker.patch.object(driver, "direct_call_tool", return_value=state)
    tab = _tab(driver)

    def respond(messages, info):
        assert {t.name for t in info.function_tools} == {"get_browser_state", "browser_click"}
        history = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if not history:
            return ModelResponse(parts=[ToolCallPart("get_browser_state", {})])
        assert research in str(history[-1].content)
        return ModelResponse(parts=[TextPart(f"Found: {research}")])

    result = await tab.interact("Research the fixture", FunctionModel(respond))
    assert result == f"Found: {research}"


@pytest.mark.anyio
async def test_driver_failure_is_safe_retry():
    call = AsyncMock(side_effect=RuntimeError("fixture-private page content"))
    tab = _tab(call)
    with pytest.raises(ModelRetry) as exc:
        await tab.invoke(call, "get_browser_state", {})
    assert "fixture-private" not in str(exc.value)


@pytest.mark.anyio
async def test_screenshot_requires_approval_and_hides_form_values():
    tab = _tab(AsyncMock())
    tab.url = "https://example.org/form?private=1"
    image = BinaryImage(data=b"dummy", media_type="image/png")
    calls = []

    async def call(name, args):
        calls.append((name, args))
        if args.get("include_screenshot"):
            return [image]
        state = _state("Your message", url="https://example.org/form?private=1")
        state["refs"][0].update(role="textbox", actions=["type", "pointer"], value="dummy-input")
        return state

    result = await tab.invoke(call, "get_browser_state", {"include_screenshot": True})
    assert result.content == [image]
    assert "dummy-input" not in str(result.return_value)
    gate_request = tab.gate.request.await_args.args[0]
    assert "画像" in gate_request.prompt and "入力内容" in gate_request.prompt
    assert "dummy-input" not in gate_request.prompt and "private=1" not in gate_request.prompt
    tab.gate.request.assert_awaited_once()
    captures = [args for name, args in calls if args.get("include_screenshot")]
    assert len(captures) == 1
    assert captures[0] == {
        "session": tab.session,
        **tab.ids,
        "include_screenshot": True,
        "include_snapshot": False,
    }


@pytest.mark.anyio
async def test_screenshot_declined_stops_without_capture(mocker):
    gate = AsyncMock()
    gate.request.return_value = False
    tab = _tab(AsyncMock(), gate)
    call = AsyncMock(return_value=_state("Send"))

    async def run(action, model, gate):
        return await tab.invoke(call, "get_browser_state", {"include_screenshot": True})

    browser = Browser("/unused", AgentTestModel(), set(), 8000)
    mocker.patch.object(browser, "_run", side_effect=run)
    result = await browser(CuaAction("job", "capture"), gate)
    assert "stopped by user" in result.output
    gate.request.assert_awaited_once()
    assert all(not c.args[1].get("include_screenshot") for c in call.await_args_list)


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["approval", "capture"])
async def test_screenshot_page_change_discarded(stage):
    tab = _tab(AsyncMock())
    image = BinaryImage(data=b"dummy", media_type="image/png")
    calls = []

    async def call(name, args):
        calls.append(args)
        if args.get("include_screenshot"):
            return [image]
        snapshots = sum(not item.get("include_screenshot") for item in calls)
        changed = (stage == "approval" and snapshots >= 2) or (stage == "capture" and snapshots >= 3)
        return _state("Send", url="https://example.org/b" if changed else "https://example.org/a")

    with pytest.raises(ModelRetry, match="page changed"):
        await tab.invoke(call, "get_browser_state", {"include_screenshot": True})
    assert sum(bool(item.get("include_screenshot")) for item in calls) == int(stage == "capture")


@pytest.mark.anyio
async def test_screenshot_only_returns_image():
    tab = _tab(AsyncMock())
    tab.url = "https://example.org/"
    image = BinaryImage(data=b"dummy", media_type="image/png")

    async def call(name, args):
        if args.get("include_screenshot"):
            return [image]
        return _state("Go", url="https://example.org/")

    result = await tab.invoke(call, "get_browser_state", {"include_screenshot": True, "include_snapshot": False})
    assert result.return_value == {"status": "ok"}
    assert result.content == [image]


@pytest.mark.anyio
async def test_profile_is_serialized_and_cancel_releases_lock(mocker):
    browser = Browser("/unused", AgentTestModel(), set(), 8000)
    started = asyncio.Event()
    calls = []

    async def wait(action, model, gate):
        calls.append(action.prompt)
        started.set()
        await asyncio.Event().wait()

    mocker.patch.object(browser, "_run", side_effect=wait)
    first = asyncio.create_task(browser(CuaAction("1", "first")))
    await started.wait()
    started.clear()
    second = asyncio.create_task(browser(CuaAction("2", "second")))
    await asyncio.sleep(0)
    assert calls == ["first"]
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.wait_for(started.wait(), 1)
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    assert calls == ["first", "second"]


class _FakeDriver:
    def __init__(self, session_result):
        self.session_result = session_result
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def direct_call_tool(self, name, args):
        self.calls.append((name, args))
        if name == "start_session":
            return self.session_result
        return {}


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", ["declined", "cancelled"])
async def test_cleanup_runs_on_decline_and_cancel(mocker, outcome):
    driver = _FakeDriver({"desktop_capture_authorized": False, "effective_scope": "window"})
    mocker.patch("my_agents.execution.browser.MCPToolset", lambda *a, **k: driver)
    mocker.patch.object(_Tab, "open", AsyncMock())
    error = Declined() if outcome == "declined" else asyncio.CancelledError()
    mocker.patch.object(_Tab, "interact", AsyncMock(side_effect=error))
    browser = Browser("/unused", AgentTestModel(), set(), 8000)
    if outcome == "declined":
        result = await browser(CuaAction("job", "task"))
        assert "stopped by user" in result.output
    else:
        with pytest.raises(asyncio.CancelledError):
            await browser(CuaAction("job", "task"))
    assert [name for name, _ in driver.calls] == ["start_session", "end_session"]
    assert driver.calls[0][1]["capture_scope"] == "window"


@pytest.mark.anyio
async def test_desktop_capture_session_rejected(mocker):
    driver = _FakeDriver({"desktop_capture_authorized": True, "effective_scope": "desktop"})
    mocker.patch("my_agents.execution.browser.MCPToolset", lambda *a, **k: driver)
    browser = Browser("/unused", AgentTestModel(), set(), 8000)
    with pytest.raises(RuntimeError, match="browser task failed"):
        await browser(CuaAction("job", "task"))
    assert [name for name, _ in driver.calls] == ["start_session", "end_session"]
