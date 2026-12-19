import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply
from pydantic_ai.messages import BinaryContent, ModelRequest, ToolReturnPart, UserPromptPart

from my_agents.agents.conversation.history import HistoryStore, model_history
from my_agents.agents.conversation.pruning import prune_cua_screenshots
from my_agents.config import Settings
from my_agents.main import create_app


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
        part.content.count("[CUA screenshot omitted]")
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and isinstance(part.content, list)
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
    assert first.content == "[CUA screenshot omitted]"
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
