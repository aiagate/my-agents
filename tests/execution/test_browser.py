from unittest.mock import AsyncMock

import pytest
from mcp.types import Tool
from pydantic_ai import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.execution import CuaAction
from my_agents.execution.browser import Browser, Scope, _process, _Tab, _transport


def test_driver_has_no_inherited_profile_grant(monkeypatch):
    monkeypatch.setenv("CUA_DRIVER_PERMISSION_MODE", "unrestricted")
    transport = _transport("/driver")
    assert transport.command == "/usr/bin/env"
    assert transport.args[0] == "-i"
    assert "CUA_DRIVER_PERMISSION_MODE=standard" in transport.args
    assert transport.args[-3:] == ["/driver", "mcp", "--text-only"]


@pytest.mark.anyio
async def test_unapproved_input_never_reaches_driver(mocker):
    transport = mocker.patch("my_agents.execution.browser._transport")
    model = AgentTestModel(
        custom_output_args={
            "public_task": True,
            "clicks": 0,
            "inputs": ["different"],
            "selections": [],
            "pointers": [],
        }
    )
    with pytest.raises(RuntimeError, match="scope"):
        await Browser("/driver", model)(CuaAction("job", "https://example.org/ type demo in Name"))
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
    assert args == {"session": args["session"], "allow_launch": True, "profile": {"mode": "isolated_new"}}


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["origin", "tab", "target"])
async def test_changed_binding_never_exposed(change):
    driver = AsyncMock()
    tab = _tab(driver)
    state = _state()
    if change == "origin":
        state["page"]["url"] = "https://other.example/"
    else:
        state[f"{change}_id"] = "other"
    driver.direct_call_tool.return_value = state
    with pytest.raises(RuntimeError, match="cross-origin|approved tab"):
        await tab.snapshot(driver.direct_call_tool)
    driver.direct_call_tool.assert_awaited_once()


def _state(*names):
    return {
        "page": {"url": "https://example.org/?private"},
        "tab_id": "tab",
        "target_id": "target",
        "screenshot": "private",
        "refs": [
            {
                "visibility": "in_viewport",
                "frame": "main",
                "actions": ["click", "type", "pointer"],
                "role": "button",
                "name": name,
                "ref": f"p1:{i}",
                "value": "private",
            }
            for i, name in enumerate(names)
        ],
        "content_refs": [],
    }


def _tab(driver, *, bound=True):
    scope = Scope(public_task=True, clicks=1, inputs=["DEMO"], selections=["Blue"], pointers=["hover"])
    tab = _Tab(driver, "https://example.org/", scope)
    if bound:
        tab.origin = ("https", "example.org", 443)
        tab.ids = {"tab_id": "tab", "target_id": "target"}
    return tab


@pytest.mark.anyio
async def test_recheck_changed_page_then_select_current_ref():
    call = AsyncMock()
    tab = _tab(AsyncMock())
    changed = _state("Back", "Go now", "private", "API key: hidden")
    fresh = _state("Back", "Go now")
    fresh["refs"][1]["ref"] = "p2:1"
    call.side_effect = [
        {},
        _state(),
        _state("Go"),
        changed,
        changed,
        fresh,
        {"delivery": {"mode": "background"}},
        _state("Done"),
    ]
    await tab.invoke(call, "browser_navigate", {"url": tab.url})
    assert not (await tab.invoke(call, "get_browser_state", {}))["refs"]
    await tab.invoke(call, "get_browser_state", {})
    assert not (await tab.invoke(call, "browser_click", {"ref": "p1:0"}))["executed"]
    view = await tab.invoke(call, "get_browser_state", {})
    assert [e["name"] for e in view["refs"]] == ["Back", "Go now"]
    assert "private" not in str(view)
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
        ("get_browser_state", {"include_screenshot": True}),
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
        assert "private" not in str(messages)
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
