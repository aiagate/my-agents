from unittest.mock import AsyncMock

import pytest
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.execution import CuaAction
from my_agents.execution.browser import Browser, Step, _Tab, _transport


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
            "url": "https://example.org/",
            "steps": [{"action": "type", "label": "Name", "text": "different"}],
        }
    )
    with pytest.raises(ValueError, match="literal"):
        await Browser("/driver", model)(CuaAction("job", "https://example.org/ type demo in Name"))
    transport.assert_not_called()


@pytest.mark.anyio
async def test_unowned_profile_rejected_before_window_lookup():
    driver = AsyncMock()
    driver.direct_call_tool.return_value = {"prepared_pid": 42, "action": "attached_existing_browser"}
    with pytest.raises(RuntimeError, match="driver-owned"):
        await _Tab(driver).open("https://example.org/")
    driver.direct_call_tool.assert_awaited_once()
    name, args = driver.direct_call_tool.await_args.args
    assert name == "browser_prepare"
    assert args == {"session": args["session"], "allow_launch": True, "profile": {"mode": "isolated_new"}}


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["https://other.example/", "https://example.org/"])
async def test_cross_origin_and_ambiguous_controls_never_clicked(url):
    driver = AsyncMock()
    tab = _Tab(driver)
    tab.origin = ("https", "example.org", 443)
    ref = {"visibility": "in_viewport", "actions": ["click"], "name": "Go", "ref": "p1:1"}
    driver.direct_call_tool.return_value = {"page": {"url": url}, "refs": [ref, ref]}
    with pytest.raises(RuntimeError, match="cross-origin" if "other" in url else "one visible"):
        await tab.execute(Step(action="click", label="Go"), 1)
    driver.direct_call_tool.assert_awaited_once()
