import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply
from models import call as tool_call
from pydantic_ai.messages import BinaryContent, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage

from my_agents.agents.conversation.history import HistoryStore, model_history
from my_agents.agents.conversation.pruning import (
    cua_screenshot_recall_toolset,
    find_cua_screenshot,
    prune_cua_screenshots,
)
from my_agents.config import Settings
from my_agents.main import create_app
from my_agents.screenshot_keys import screenshot_key


def _png(tag: bytes) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + tag


def _block(raw: bytes) -> dict[str, Any]:
    return {
        "kind": "binary",
        "data": base64.urlsafe_b64encode(raw).decode(),
        "media_type": "image/png",
        "vendor_metadata": None,
        "identifier": "dummy",
    }


def _content(*items: Any) -> str:
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _pair(call_id: str, name: str, raw: bytes, text: str = "state text") -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": _content(_block(raw), text)},
    ]


def _history(count: int, *, name: str = "cua_get_window_state") -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
    for index in range(count):
        messages.extend(_pair(f"call-{index}", name, _png(f"image-{index}".encode()), f"text-{index}"))
    return messages


def _images(messages: list[Any]) -> list[bytes]:
    return [
        item.data
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, list)
        for item in part.content
        if isinstance(item, BinaryContent) and item.is_image
    ]


def _placeholders(messages: list[Any]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, list)
        for item in part.content
        if isinstance(item, str) and "[CUA screenshot omitted]" in item
    )


@pytest.mark.parametrize(
    ("total", "hidden"),
    [(0, 0), (9, 0), (10, 7), (11, 7), (16, 7), (17, 14), (23, 14), (24, 21), (38, 35)],
)
def test_prunes_in_batches_keeping_latest_three_images(total: int, hidden: int) -> None:
    history = _history(total)
    messages = model_history(history)
    pruned = prune_cua_screenshots(messages)

    assert _images(pruned) == [_png(f"image-{index}".encode()) for index in range(hidden, total)]
    assert _placeholders(pruned) == hidden
    # Request-only pruning leaves the source messages and their images intact.
    assert len(_images(messages)) == total
    for message in messages:
        if isinstance(message, ModelRequest):
            assert not any(
                part.content.count("[CUA screenshot omitted]")
                for part in message.parts
                if isinstance(part, ToolReturnPart) and isinstance(part.content, list)
            )


def test_preserves_tool_text_calls_attachments_and_non_cua_images() -> None:
    history = _history(10)
    history.extend(_pair("view-1", "view_media", _png(b"attachment"), "viewer text"))
    messages = model_history(history)
    messages.insert(
        1,
        ModelRequest(parts=[UserPromptPart(content=[BinaryContent(data=_png(b"upload"), media_type="image/png")])]),
    )

    pruned = prune_cua_screenshots(messages)

    assert _images(pruned)[-4:] == [
        _png(b"image-7"),
        _png(b"image-8"),
        _png(b"image-9"),
        _png(b"attachment"),
    ]
    upload_request = pruned[1]
    assert isinstance(upload_request, ModelRequest)
    upload_part = upload_request.parts[0]
    assert isinstance(upload_part, UserPromptPart)
    assert isinstance(upload_part.content, list)
    upload = upload_part.content[0]
    assert isinstance(upload, BinaryContent) and upload.data == _png(b"upload")
    tool_parts: dict[str, ToolReturnPart] = {}
    for message in pruned:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                tool_parts[part.tool_call_id] = part
    assert set(tool_parts) == {f"call-{index}" for index in range(10)} | {"view-1"}
    for call_id, text in (("call-0", "text-0"), ("call-9", "text-9"), ("view-1", "viewer text")):
        content = tool_parts[call_id].content
        assert isinstance(content, list)
        assert text in content


def test_replaces_single_image_tool_content_with_placeholder() -> None:
    messages = [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "cua_get_window_state",
                    BinaryContent(data=_png(f"single-{index}".encode()), media_type="image/png"),
                    f"call-{index}",
                )
            ]
        )
        for index in range(10)
    ]

    pruned = prune_cua_screenshots(messages)

    first_message = pruned[0]
    assert isinstance(first_message, ModelRequest)
    first = first_message.parts[0]
    assert isinstance(first, ToolReturnPart)
    assert first.tool_call_id == "call-0"
    assert isinstance(first.content, str)
    assert first.content.startswith("[CUA screenshot omitted]")
    last_message = pruned[-1]
    assert isinstance(last_message, ModelRequest)
    last = last_message.parts[0]
    assert isinstance(last, ToolReturnPart)
    assert isinstance(last.content, BinaryContent) and last.content.data == _png(b"single-9")


def test_new_run_sends_pruned_images_but_saved_history_and_pwa_keep_them(tmp_path: Path) -> None:
    raw_images = [_png(f"integration-{index}".encode()) for index in range(10)]
    history = [{"role": "user", "content": "start"}]
    for index, raw in enumerate(raw_images):
        history.extend(_pair(f"call-{index}", "cua_get_window_state", raw, f"text-{index}"))
    store = HistoryStore(tmp_path / "context.json")
    store.save(history)
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )
    llm = ScriptedModel([reply("done")])
    app = create_app(settings, llm=llm, history=store, enable_scheduler=False)
    with TestClient(app) as client:
        before = client.get("/ag-ui/threads/main/messages").json()["messages"]
        tool_messages = [message for message in before if message["role"] == "tool"]
        [first_key] = [
            item["key"]
            for item in json.loads(tool_messages[0]["content"])
            if isinstance(item, dict) and item.get("type") == "screenshot"
        ]
        assert client.get(f"/ag-ui/threads/main/screenshots/{first_key}").content == raw_images[0]

        response = client.post(
            "/ag-ui",
            json={
                "threadId": "main",
                "runId": "run-1",
                "protocolVersion": "1.0",
                "state": {},
                "messages": [{"id": "u1", "role": "user", "content": "continue"}],
                "tools": [],
                "context": [],
                "forwardedProps": {},
            },
        )
        assert response.status_code == 200

        sent = json.dumps(llm.calls[-1], ensure_ascii=False)
        for raw in raw_images[:7]:
            assert base64.b64encode(raw).decode() not in sent
            assert base64.urlsafe_b64encode(raw).decode() not in sent
        for raw in raw_images[7:]:
            assert base64.urlsafe_b64encode(raw).decode() in sent
        assert sent.count("[CUA screenshot omitted]") == 7

        saved_text = store.path.read_text(encoding="utf-8")
        for raw in raw_images:
            assert base64.urlsafe_b64encode(raw).decode() in saved_text
        assert client.get(f"/ag-ui/threads/main/screenshots/{first_key}").content == raw_images[0]


def _ag_ui_content(text: str) -> dict[str, Any]:
    return {
        "threadId": "main",
        "runId": f"run-{text}",
        "protocolVersion": "1.0",
        "state": {},
        "messages": [{"id": f"u-{text}", "role": "user", "content": text}],
        "tools": [],
        "context": [],
        "forwardedProps": {},
    }


def test_omitted_markers_carry_pwa_compatible_keys_and_block_source_is_unchanged() -> None:
    raw_images = [_png(f"marker-{index}".encode()) for index in range(10)]
    messages = model_history(_history_from_images(raw_images))

    pruned = prune_cua_screenshots(messages)

    first = pruned[2]
    assert isinstance(first, ModelRequest)
    part = first.parts[0]
    assert isinstance(part, ToolReturnPart) and isinstance(part.content, list)
    marker = part.content[0]
    assert isinstance(marker, str)
    key = screenshot_key("image/png", raw_images[0])
    assert f"key={key}" in marker
    assert "view_cua_screenshot" in marker
    assert find_cua_screenshot(messages, key) == ("image/png", raw_images[0])
    assert find_cua_screenshot(messages, "0" * 64) is None


def _history_from_images(raw_images: list[bytes], *, tool_name: str = "cua_get_window_state") -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
    for index, raw in enumerate(raw_images):
        history.extend(_pair(f"call-{index}", tool_name, raw, f"text-{index}"))
    return history


def test_find_cua_screenshot_uses_key_not_index_and_ignores_other_tools() -> None:
    images = [_png(b"first"), _png(b"second")]
    first_key = screenshot_key("image/png", images[0])
    second_key = screenshot_key("image/png", images[1])
    messages = model_history(_history_from_images(images))

    assert find_cua_screenshot(messages, first_key) == ("image/png", images[0])
    assert find_cua_screenshot(messages, second_key) == ("image/png", images[1])

    edited = model_history(_history_from_images([images[1]], tool_name="cua_get_window_state"))
    assert find_cua_screenshot(edited, first_key) is None
    assert find_cua_screenshot(edited, second_key) == ("image/png", images[1])

    other_tool = model_history(_history_from_images([images[0]], tool_name="view_media"))
    assert find_cua_screenshot(other_tool, first_key) is None


@pytest.mark.anyio
async def test_recall_tool_requires_key_and_timeout_and_reports_bad_keys() -> None:
    toolset = cua_screenshot_recall_toolset(lambda _ctx: [])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool_def = (await toolset.get_tools(ctx))["view_cua_screenshot"].tool_def
    schema = tool_def.parameters_json_schema
    assert schema["required"] == ["key", "timeout_sec"]
    assert schema["properties"]["timeout_sec"]["type"] == "integer"
    assert schema["properties"]["timeout_sec"]["exclusiveMinimum"] == 0
    assert "default" not in schema["properties"]["timeout_sec"]

    tool = (await toolset.get_tools(ctx))["view_cua_screenshot"]
    invalid = await toolset.call_tool("view_cua_screenshot", {"key": "not-a-key", "timeout_sec": 5}, ctx, tool)
    assert "invalid" in invalid["error"]
    missing = await toolset.call_tool("view_cua_screenshot", {"key": "0" * 64, "timeout_sec": 5}, ctx, tool)
    assert "not available" in missing["error"] and "do not guess" in missing["error"]


@pytest.mark.anyio
async def test_foreground_recalls_only_requested_image_for_next_step_and_not_later(tmp_path: Path) -> None:
    raw_images = [_png(f"recall-{index}".encode()) for index in range(10)]
    first_key = screenshot_key("image/png", raw_images[0])
    second_key = screenshot_key("image/png", raw_images[1])
    store = HistoryStore(tmp_path / "context.json")
    store.save(_history_from_images(raw_images))
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )
    llm = ScriptedModel(
        [
            reply("", (tool_call("recall-1", "view_cua_screenshot", {"key": first_key, "timeout_sec": 5}),)),
            reply("", (tool_call("recall-2", "view_cua_screenshot", {"key": second_key, "timeout_sec": 5}),)),
            reply("first and second recalled"),
            reply("next turn"),
        ]
    )
    app = create_app(settings, llm=llm, history=store, enable_scheduler=False)
    first_b64 = base64.urlsafe_b64encode(raw_images[0]).decode()
    second_b64 = base64.urlsafe_b64encode(raw_images[1]).decode()
    with TestClient(app) as client:
        assert client.post("/ag-ui", json=_ag_ui_content("first")).status_code == 200
        first_sent = json.dumps(llm.calls[0], ensure_ascii=False)
        assert first_b64 not in first_sent and second_b64 not in first_sent
        assert first_key in first_sent and "view_cua_screenshot" in first_sent

        second_sent = json.dumps(llm.calls[1], ensure_ascii=False)
        assert first_b64 in second_sent
        assert second_b64 not in second_sent

        third_sent = json.dumps(llm.calls[2], ensure_ascii=False)
        assert second_b64 in third_sent
        assert first_b64 not in third_sent

        assert client.post("/ag-ui", json=_ag_ui_content("later")).status_code == 200
        later_sent = json.dumps(llm.calls[3], ensure_ascii=False)
        assert first_b64 not in later_sent and second_b64 not in later_sent
        assert later_sent.count("[CUA screenshot omitted]") == 7

        saved = store.load()
        recall_tools = [
            entry
            for entry in saved
            if entry.get("role") == "tool" and entry.get("tool_call_id") in {"recall-1", "recall-2"}
        ]
        assert len(recall_tools) == 2
        for entry, key, raw in zip(recall_tools, (first_key, second_key), raw_images[:2], strict=True):
            payload = json.loads(entry["content"])
            assert payload == {"key": key, "media_type": "image/png", "bytes": len(raw)}
            assert base64.urlsafe_b64encode(raw).decode() not in entry["content"]
        saved_text = store.path.read_text(encoding="utf-8")
        for raw in raw_images:
            assert base64.urlsafe_b64encode(raw).decode() in saved_text
        for key, raw in ((first_key, raw_images[0]), (second_key, raw_images[1])):
            assert client.get(f"/ag-ui/threads/main/screenshots/{key}").content == raw


@pytest.mark.anyio
async def test_foreground_recall_failure_returns_explicit_error_without_injecting(tmp_path: Path) -> None:
    raw_images = [_png(f"fail-{index}".encode()) for index in range(10)]
    missing_key = "f" * 64
    store = HistoryStore(tmp_path / "context.json")
    store.save(_history_from_images(raw_images))
    settings = Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )
    llm = ScriptedModel(
        [
            reply("", (tool_call("fail-1", "view_cua_screenshot", {"key": missing_key, "timeout_sec": 5}),)),
            reply("screenshot unavailable; I will not guess"),
        ]
    )
    app = create_app(settings, llm=llm, history=store, enable_scheduler=False)
    with TestClient(app) as client:
        assert client.post("/ag-ui", json=_ag_ui_content("unavailable")).status_code == 200
        sent = json.dumps(llm.calls[-1], ensure_ascii=False)
        assert missing_key in sent
        assert "not available in this history" in sent
        assert "do not guess" in sent
        assert base64.urlsafe_b64encode(raw_images[0]).decode() not in sent
        saved = store.load()
        fail_tool = next(entry for entry in saved if entry.get("tool_call_id") == "fail-1")
        assert "do not guess" in json.loads(fail_tool["content"])["error"]
