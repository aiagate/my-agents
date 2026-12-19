import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply
from models import call as tool_call
from pydantic_ai import BinaryContent, FunctionToolset

from my_agents.agents.conversation import HistoryStore
from my_agents.agents.conversation.history import model_history
from my_agents.config import Settings
from my_agents.interfaces.ag_ui import screenshots
from my_agents.main import create_app


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )


def _png(tag: bytes) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + tag


def _block(raw: bytes, *, media_type: str = "image/png") -> dict[str, Any]:
    return {
        "kind": "binary",
        "data": base64.urlsafe_b64encode(raw).decode(),
        "media_type": media_type,
        "vendor_metadata": None,
        "identifier": "dummy",
    }


def _content(*items: Any) -> str:
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _screenshot_keys(content: str) -> list[str]:
    return [item["key"] for item in json.loads(content) if isinstance(item, dict) and item.get("type") == "screenshot"]


def test_sanitize_replaces_multiple_images_and_preserves_text_and_non_images() -> None:
    first, second = _png(b"first"), _png(b"second")
    content = _content(_block(first), "status text", _block(second), {"code": "click_failed"})

    cleaned = screenshots.sanitize_tool_content(content)

    assert base64.urlsafe_b64encode(first).decode() not in cleaned
    assert base64.urlsafe_b64encode(second).decode() not in cleaned
    assert "status text" in cleaned and "click_failed" in cleaned
    payload = json.loads(cleaned)
    assert [item["mediaType"] for item in payload if isinstance(item, dict) and item.get("type") == "screenshot"] == [
        "image/png",
        "image/png",
    ]
    keys = _screenshot_keys(cleaned)
    assert len(keys) == 2 and keys[0] != keys[1]
    assert screenshots.find_screenshot(content, keys[0]) == ("image/png", first)
    assert screenshots.find_screenshot(content, keys[1]) == ("image/png", second)
    assert screenshots.find_screenshot(content, "0" * 64) is None
    assert screenshots.find_screenshot(content, "not-a-key") is None


@pytest.mark.parametrize(
    "content",
    [
        "plain tool result",
        '{"stdout":"marker\\n","stderr":"","exit_code":0,"timed_out":false}',
        '[{"type":"missing","loc":["timeout_sec"],"msg":"Field required"}]',
        _content("text only", {"kind": "binary", "data": "QQ==", "media_type": "audio/wav"}),
    ],
)
def test_sanitize_leaves_other_tool_content_unchanged(content: str) -> None:
    assert screenshots.sanitize_tool_content(content) == content


def test_tool_screenshots_are_stripped_from_stream_messages_and_fetched_on_demand(tmp_path: Path) -> None:
    raw = _png(b"integration")
    encoded = base64.b64encode(raw).decode()
    tools = FunctionToolset()

    @tools.tool_plain
    def cua_get_window_state() -> list[Any]:
        return [BinaryContent(data=raw, media_type="image/png"), "window text"]

    llm = ScriptedModel()
    llm.respond.side_effect = [
        reply("", (tool_call("call-1", "cua_get_window_state", {}),)),
        reply("done", ()),
    ]
    app = create_app(_settings(tmp_path), llm=llm, toolsets=(tools,), enable_scheduler=False)
    with TestClient(app) as client:
        events = [
            json.loads(line[5:])
            for line in client.post(
                "/ag-ui",
                json={
                    "threadId": "main",
                    "runId": "run-1",
                    "protocolVersion": "1.0",
                    "state": {},
                    "messages": [{"id": "u1", "role": "user", "content": "look"}],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {},
                },
            ).text.splitlines()
            if line.startswith("data:")
        ]
        result = next(event for event in events if event["type"] == "TOOL_CALL_RESULT")
        assert encoded not in result["content"]
        assert "window text" in result["content"]
        [key] = _screenshot_keys(result["content"])

        messages_response = client.get("/ag-ui/threads/main/messages")
        assert messages_response.headers["cache-control"] == "no-store"
        tool_message = next(m for m in messages_response.json()["messages"] if m["role"] == "tool")
        assert encoded not in tool_message["content"]
        assert "window text" in tool_message["content"]
        assert _screenshot_keys(tool_message["content"]) == [key]

        fetched = client.get(f"/ag-ui/threads/main/screenshots/{key}")
        assert fetched.status_code == 200
        assert fetched.content == raw
        assert fetched.headers["content-type"] == "image/png"
        assert fetched.headers["cache-control"] == "no-store"
        assert fetched.headers["x-content-type-options"] == "nosniff"
        assert client.get(f"http://evil.example/ag-ui/threads/main/screenshots/{key}").status_code == 403
        assert client.get("/ag-ui/threads/main/screenshots/" + "0" * 64).status_code == 404

        # Saved history and the next model request keep the actual image.
        saved = app.state.history.load()
        saved_tool = next(entry for entry in saved if entry["role"] == "tool")
        assert encoded in saved_tool["content"]
        assert any(
            isinstance(part, BinaryContent) and part.data == raw and part.media_type == "image/png"
            for message in model_history(saved)
            for request_part in message.parts
            if isinstance(getattr(request_part, "content", None), list)
            for part in request_part.content
        )
        assert encoded in str(llm.calls[-1])


@pytest.mark.anyio
async def test_live_snapshot_hides_screenshot_and_existing_attachment_stays(tmp_path: Path) -> None:
    raw = _png(b"live")
    attachment = base64.b64encode(b"attachment").decode()
    store = HistoryStore(tmp_path / "context.json")
    store.save(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "data", "mimeType": "image/png", "value": attachment}},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "cua_get_window_state", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": _content(_block(raw), "tree text")},
        ]
    )
    app = create_app(_settings(tmp_path), llm=ScriptedModel(), history=store, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        live = app.state.ag_ui.live.subscribe()
        try:
            async for frame in live:
                for line in frame.splitlines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    if event["type"] != "MESSAGES_SNAPSHOT":
                        continue
                    snapshot = event["messages"]
                    assert base64.urlsafe_b64encode(raw).decode() not in json.dumps(snapshot)
                    assert base64.b64encode(raw).decode() not in json.dumps(snapshot)
                    user_message = next(m for m in snapshot if m["role"] == "user")
                    assert user_message["content"][1]["source"]["value"] == attachment
                    tool_message = next(m for m in snapshot if m["role"] == "tool")
                    assert "tree text" in tool_message["content"]
                    assert len(_screenshot_keys(tool_message["content"])) == 1
                    return
            raise AssertionError("MESSAGES_SNAPSHOT not received")
        finally:
            await live.aclose()


def test_pruned_history_never_returns_a_different_screenshot(tmp_path: Path) -> None:
    first, second = _png(b"first image"), _png(b"second image")

    def pair(call_id: str, raw: bytes) -> list[dict[str, Any]]:
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "cua_get_window_state", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": _content(_block(raw), call_id)},
        ]

    store = HistoryStore(tmp_path / "context.json")
    first_pair, second_pair = pair("call-1", first), pair("call-2", second)
    store.save([{"role": "user", "content": "first"}, *first_pair, {"role": "user", "content": "second"}, *second_pair])
    app = create_app(_settings(tmp_path), llm=ScriptedModel(), history=store, enable_scheduler=False)
    with TestClient(app) as client:
        before = client.get("/ag-ui/threads/main/messages").json()["messages"]
        tool_messages = [m for m in before if m["role"] == "tool"]
        [first_key] = _screenshot_keys(tool_messages[0]["content"])
        [second_key] = _screenshot_keys(tool_messages[1]["content"])
        assert client.get(f"/ag-ui/threads/main/screenshots/{first_key}").content == first
        assert client.get(f"/ag-ui/threads/main/screenshots/{second_key}").content == second

        store.save([{"role": "user", "content": "second"}, *second_pair])
        assert client.get(f"/ag-ui/threads/main/screenshots/{first_key}").status_code == 404
        assert client.get(f"/ag-ui/threads/main/screenshots/{second_key}").content == second
