import asyncio
from unittest.mock import AsyncMock

import pytest
from mcp.types import Tool
from pydantic_ai import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import BinaryImage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.execution import CuaAction
from my_agents.execution.browser import Browser, Declined, Scope, _process, _Tab, _transport, check_url


def test_driver_has_no_inherited_profile_grant(monkeypatch):
    monkeypatch.setenv("CUA_DRIVER_PERMISSION_MODE", "unrestricted")
    transport = _transport("/driver")
    assert transport.command == "/usr/bin/env"
    assert transport.args[0] == "-i"
    assert "CUA_DRIVER_PERMISSION_MODE=standard" in transport.args
    assert transport.args[-2:] == ["/driver", "mcp"]


@pytest.mark.anyio
async def test_unapproved_input_never_reaches_driver(mocker):
    transport = mocker.patch("my_agents.execution.browser._transport")
    model = AgentTestModel(
        custom_output_args={
            "authorized": True,
            "risky_navigation": False,
            "clicks": 0,
            "inputs": ["different"],
            "selections": [],
            "pointers": [],
        }
    )
    with pytest.raises(RuntimeError, match="scope"):
        await Browser("/driver", model, set(), 8000)(CuaAction("job", "https://example.org/ type demo in Name"))
    transport.assert_not_called()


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
    driver = AsyncMock()
    tab = _tab(driver)
    state = _state()
    if change == "origin":
        state["page"]["url"] = "http://localhost:8000/pwa/"
    else:
        state[f"{change}_id"] = "other"
    driver.direct_call_tool.return_value = state
    with pytest.raises(RuntimeError, match="own application|approved tab"):
        await tab.snapshot(driver.direct_call_tool)
    driver.direct_call_tool.assert_awaited_once()


def _state(*names):
    return {
        "page": {"url": "https://example.org/?fixture-private"},
        "tab_id": "tab",
        "target_id": "target",
        "screenshot": "fixture-private",
        "refs": [
            {
                "visibility": "in_viewport",
                "frame": "main",
                "actions": ["click", "type", "pointer"],
                "role": "button",
                "name": name,
                "ref": f"p1:{i}",
                "value": "fixture-private",
            }
            for i, name in enumerate(names)
        ],
        "content_refs": [],
    }


def _tab(driver, *, bound=True):
    scope = Scope(
        authorized=True, risky_navigation=False, clicks=1, inputs=["DEMO"], selections=["Blue"], pointers=["hover"]
    )
    gate = AsyncMock()
    gate.request.return_value = True
    tab = _Tab(driver, ["https://example.org/"], scope, "job", gate, {"localhost"}, 8000)
    if bound:
        tab.ids = {"tab_id": "tab", "target_id": "target"}
    return tab


@pytest.mark.anyio
async def test_recheck_changed_page_then_select_current_ref():
    call = AsyncMock()
    tab = _tab(AsyncMock())
    changed = _state("Back", "Go now", "fixture-private", "API key: hidden")
    fresh = _state("Back", "Go now")
    fresh["refs"][1]["ref"] = "p2:1"
    call.side_effect = [
        _state(),
        _state("Go"),
        changed,
        changed,
        fresh,
        {"delivery": {"mode": "background"}},
        _state("Done"),
    ]
    tab.navigated = True
    tab.driver.direct_call_tool.return_value = {}
    assert not (await tab.invoke(call, "get_browser_state", {}))["refs"]
    await tab.invoke(call, "get_browser_state", {})
    assert not (await tab.invoke(call, "browser_click", {"ref": "p1:0"}))["executed"]
    view = await tab.invoke(call, "get_browser_state", {})
    assert [e["name"] for e in view["refs"]] == ["Back", "Go now"]
    assert "fixture-private" not in str(view)
    await tab.invoke(call, "browser_click", {"ref": "p1:1"})
    assert not tab.observation
    assert call.await_args is not None
    assert call.await_args.args == (
        "browser_click",
        {"session": tab.session, **tab.ids, "ref": "p2:1", "input_route": "dom_event", "delivery_mode": "background"},
    )
    assert (await tab.invoke(call, "get_browser_state", {}))["refs"][0]["name"] == "Done"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("browser_navigate", {"url": "https://other.example/"}),
        ("browser_type", {"ref": "p1:0", "text": "injected"}),
        ("browser_pointer", {"ref": "p1:0", "action": "drag"}),
        ("browser_click", {"ref": "p1:0", "tab_id": "other"}),
        ("browser_click", {"x": 0, "y": 0}),
        ("browser_click", {"ref": "stale"}),
        ("browser_select", {"ref": "p1:0", "value": "hidden"}),
        ("get_browser_state", {"screenshot_clip": {}}),
        ("get_browser_state", {"pid": 1}),
        ("end_session", {}),
    ],
)
async def test_no_mutation_outside_grant(tool, args):
    tab = _tab(AsyncMock())
    call = AsyncMock(return_value=_state("Go", "Go"))
    tab.navigated = True
    await tab.invoke(call, "get_browser_state", {})
    with pytest.raises((RuntimeError, ModelRetry)):
        await tab.invoke(call, tool, args)
    assert all(c.args[0] == "get_browser_state" for c in call.await_args_list)


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["ambiguous", "completed"])
async def test_agent_abstains_on_duplicate_labels_and_cannot_finish_on_old_state(status, mocker):
    tools = [
        Tool(name=name, input_schema={"type": "object", "properties": {}})
        for name in ("get_browser_state", "browser_click", "end_session")
    ]
    driver = MCPToolset(_transport("/unused"), tools=tools, process_tool_call=_process)
    direct = mocker.patch.object(driver, "direct_call_tool", return_value=_state("Go", "Go"))
    tab = _tab(driver)
    tab.navigated = True

    def respond(messages, info):
        assert {t.name for t in info.function_tools} == {"get_browser_state", "browser_click"}
        assert "fixture-private" not in str(messages)
        views = [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if len(views) < 2:
            return ModelResponse(parts=[ToolCallPart("get_browser_state", {})])
        assert [e["name"] for e in views[-1]["refs"]] == ["Go", "Go"]
        args = {"status": status, "observation": views[0]["observation"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    if status == "completed":
        with pytest.raises(RuntimeError, match="current observation"):
            await tab.interact("Click Go", FunctionModel(respond))
    else:
        assert (await tab.interact("Click Go", FunctionModel(respond))).status == "ambiguous"
    assert [c.args[0] for c in direct.await_args_list] == ["get_browser_state", "get_browser_state"]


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


@pytest.mark.anyio
@pytest.mark.parametrize(("role", "value"), [("searchbox", ""), ("textbox", "dummy-input")])
async def test_screenshot_of_form_requires_approval(role, value):
    tab = _tab(AsyncMock())
    tab.navigated = True
    gate = AsyncMock()
    gate.request.return_value = True
    tab.gate = gate
    state = _state("Search")
    state["refs"][0].update(role=role, value=value)
    image = BinaryImage(data=b"dummy", media_type="image/png")

    async def driver(name, args):
        if args["include_screenshot"]:
            gate.request.assert_awaited_once()
            assert args == {"session": tab.session, **tab.ids, "include_screenshot": True, "include_snapshot": False}
            return [image]
        return state

    with pytest.raises(ModelRetry, match="Read the text"):
        await tab.invoke(driver, "get_browser_state", {"include_screenshot": True})
    view = await tab.invoke(driver, "get_browser_state", {})
    assert "dummy-input" not in str(view)
    result = await tab.invoke(driver, "get_browser_state", {"include_screenshot": True})
    assert result.content == [image]
    gate.request.assert_awaited_once()
    prompt = gate.request.await_args.args[0].prompt
    assert "入力内容" in prompt and "画像" in prompt
    assert "dummy-input" not in prompt and "fixture-private" not in prompt


@pytest.mark.anyio
async def test_declined_form_screenshot_stops_without_capture(mocker):
    tab = _tab(AsyncMock())
    tab.navigated = True
    gate = AsyncMock()
    gate.request.return_value = False
    tab.gate = gate
    call = AsyncMock(return_value=_state("Send"))
    await tab.invoke(call, "get_browser_state", {})

    async def run(action, model, gate):
        return await tab.invoke(call, "get_browser_state", {"include_screenshot": True})

    browser = Browser("/unused", AgentTestModel(), set(), 8000)
    mocker.patch.object(browser, "_run", side_effect=run)
    result = await browser(CuaAction("job", "capture"), gate)
    assert "stopped by user" in result.output
    gate.request.assert_awaited_once()
    assert all(not c.args[1]["include_screenshot"] for c in call.await_args_list)


@pytest.mark.anyio
@pytest.mark.parametrize("during_capture", [False, True])
async def test_form_screenshot_discarded_on_page_change(during_capture):
    tab = _tab(AsyncMock())
    tab.navigated = True
    state = _state("Send")
    changed = _state("Send")
    changed["page"]["url"] = "https://example.org/?changed"
    capture = [state, [BinaryImage(data=b"dummy", media_type="image/png")]] if during_capture else []
    call = AsyncMock(side_effect=[state, state, *capture, changed])
    await tab.invoke(call, "get_browser_state", {})
    with pytest.raises(RuntimeError, match="page changed"):
        await tab.invoke(call, "get_browser_state", {"include_screenshot": True})
    assert any(c.args[1]["include_screenshot"] for c in call.await_args_list) == during_capture


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/x",
        "javascript:alert(1)",
        "https://a:b@example.org",
        "https://example.org/?token=xxx",
        "http://localhost:8000/api/approvals",
        "http://127.1:8000/pwa/",
        "http://%6cocalhost:8000/",
        "https://myapp.example/pwa/",
    ],
)
def test_unsafe_url_rejected(url):
    with pytest.raises(RuntimeError):
        check_url(url, {"localhost", "127.0.0.1", "myapp.example"}, 8000)


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["http://127.0.0.1:9012/", "http://[::1]/", "https://10.0.0.1/", "https://intranet/"])
async def test_direct_read_without_approval(url):
    tab = _tab(AsyncMock())
    tab.urls = [url]
    tab.gate = None
    call = AsyncMock(return_value={})
    await tab.invoke(call, "browser_navigate", {"url": url})
    call.assert_awaited_once_with("browser_navigate", {"session": tab.session, **tab.ids, "url": url})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("browser_navigate", {"url": "https://example.org/?q=demo"}),
        ("browser_type", {"text": "DEMO"}),
        ("browser_select", {"label": "Blue"}),
        ("browser_pointer", {"action": "hover"}),
        ("browser_click", {}),
    ],
)
async def test_decline_before_any_delivery(name, args):
    tab = _tab(AsyncMock())
    gate = AsyncMock()
    gate.request.return_value = False
    tab.gate = gate
    state = _state("Go")
    state["refs"][0]["actions"].append("select")
    call = AsyncMock(return_value=state)
    tab.navigated = True
    await tab.invoke(call, "get_browser_state", {})
    if name == "browser_navigate":
        tab.urls.append(args["url"])
    else:
        args = {**args, "ref": "p1:0"}
    with pytest.raises(Declined):
        await tab.invoke(call, name, args)
    gate.request.assert_awaited_once()
    assert call.await_count == 1


@pytest.mark.anyio
async def test_approval_does_not_follow_a_redirect_to_an_identical_control():
    tab = _tab(AsyncMock())
    tab.navigated = True
    gate = AsyncMock()
    gate.request.return_value = True
    tab.gate = gate
    redirected = _state("Go")
    redirected["page"]["url"] = "https://other.example/"
    call = AsyncMock(side_effect=[_state("Go"), redirected])
    await tab.invoke(call, "get_browser_state", {})
    result = await tab.invoke(call, "browser_click", {"ref": "p1:0"})
    assert not result["executed"]
    assert "fixture-private" not in gate.request.await_args.args[0].prompt
    assert all(c.args[0] == "get_browser_state" for c in call.await_args_list)
