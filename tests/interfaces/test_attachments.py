"""Attachment streaming upload, retrieval, and AG-UI B-2 handoff tests."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from models import ScriptedModel, reply

from my_agents.config import Settings
from my_agents.interfaces.attachments import AttachmentStore, AttachmentTooLargeError
from my_agents.main import create_app

_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_JPG = b"\xff\xd8\xff\xe0\x00\x10JFIF"
_GIF = b"GIF89a\x01\x00\x01\x00"
_WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 "
_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
_MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00"
_PDF = b"%PDF-1.4\n%dummy\n"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )


async def _chunks(data: bytes, size: int = 4):
    for i in range(0, len(data), size):
        yield data[i : i + size]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "declared", "expected_mime", "expected_kind", "filename"),
    [
        (_PNG, "image/png", "image/png", "image", "flyer.png"),
        (_JPG, "image/jpeg", "image/jpeg", "image", "photo.jpg"),
        (_GIF, "image/gif", "image/gif", "image", "anim.gif"),
        (_WEBP, "image/webp", "image/webp", "image", "pic.webp"),
        (_WAV, "audio/x-wav", "audio/wav", "audio", "memo.wav"),
        (_MP3, "audio/mp3", "audio/mpeg", "audio", "clip.mp3"),
        (_PDF, "application/pdf", "application/pdf", "document", "チラシ.pdf"),
        (_PDF, "application/octet-stream", "application/pdf", "document", "mobile.pdf"),
    ],
)
async def test_attachment_store_saves_and_resolves_supported_formats(
    tmp_path: Path,
    payload: bytes,
    declared: str,
    expected_mime: str,
    expected_kind: str,
    filename: str,
) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"))
    record = await store.save_stream(_chunks(payload), content_type=declared, filename=filename)

    assert record.mime_type == expected_mime
    assert record.kind == expected_kind
    assert record.size == len(payload)
    assert record.path == f"/workspace/attachments/{record.id}"
    assert (store.root / record.id).read_bytes() == payload

    resolved = store.resolve_existing(record.id)
    assert resolved.id == record.id
    assert resolved.mime_type == expected_mime
    assert resolved.kind == expected_kind
    assert resolved.size == len(payload)


@pytest.mark.anyio
async def test_attachment_store_enforces_size_limit_and_cleans_temp_file(tmp_path: Path) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"), max_bytes=8)
    with pytest.raises(AttachmentTooLargeError):
        await store.save_stream(_chunks(_PNG), content_type="image/png", filename="big.png")
    assert list(store.root.iterdir()) == []


@pytest.mark.anyio
async def test_attachment_store_rejects_spoofed_or_empty_uploads_and_symlinks(tmp_path: Path) -> None:
    store = AttachmentStore(tmp_path / "ws", agent_workspace_path=Path("/workspace"))

    with pytest.raises(ValueError, match="empty"):
        await store.save_stream(_chunks(b""), content_type="application/pdf", filename="empty.pdf")

    with pytest.raises(ValueError, match="unsupported"):
        await store.save_stream(_chunks(b"<svg/>"), content_type="image/svg+xml", filename="bad.svg")

    with pytest.raises(ValueError, match="mismatched"):
        await store.save_stream(_chunks(_PNG), content_type="application/pdf", filename="fake.pdf")

    store.root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "secret.png"
    outside.write_bytes(_PNG)
    (store.root / "link.png").symlink_to(outside)

    with pytest.raises(FileNotFoundError):
        store.resolve_existing("link.png")
    with pytest.raises(ValueError, match="invalid"):
        store.resolve_existing("../secret.png")


def test_attachment_api_and_ag_ui_b2_roundtrip(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = ScriptedModel([reply("確認しました")])
    app = create_app(settings, llm=llm, enable_scheduler=False)

    with TestClient(app) as client:
        pdf_res = client.post(
            "/api/attachments",
            content=_PDF,
            headers={"Content-Type": "application/pdf", "X-Filename": "flyer.pdf"},
        )
        assert pdf_res.status_code == 201
        pdf_meta = pdf_res.json()
        assert pdf_meta["kind"] == "document"
        assert pdf_meta["mimeType"] == "application/pdf"
        assert pdf_meta["filename"] == "flyer.pdf"

        fetched = client.get(f"/api/attachments/{pdf_meta['id']}")
        assert fetched.status_code == 200
        assert fetched.content == _PDF
        assert fetched.headers["content-type"] == "application/pdf"
        assert fetched.headers["x-content-type-options"] == "nosniff"

        assert client.get("/api/attachments/missing.pdf").status_code == 404
        assert (
            client.post("/api/attachments", content=b"", headers={"Content-Type": "application/pdf"}).status_code == 400
        )
        assert (
            client.post("/api/attachments", content=b"plain text", headers={"Content-Type": "text/plain"}).status_code
            == 400
        )

        # Send uploaded attachment through AG-UI and verify B-2 path-only LLM input and clean history.
        agui_payload = {
            "threadId": "main",
            "runId": "run-pdf",
            "protocolVersion": "1.0",
            "state": {},
            "messages": [
                {
                    "id": "u1",
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "特売品を読んで"},
                        {
                            "type": "document",
                            "source": {"type": "file", "value": pdf_meta["id"], "mimeType": "application/pdf"},
                            "metadata": {"filename": "flyer.pdf", "path": "/etc/passwd", "size": 999999},
                        },
                    ],
                }
            ],
            "tools": [],
            "context": [],
            "forwardedProps": {},
        }
        run_res = client.post("/ag-ui", json=agui_payload)
        assert run_res.status_code == 200

        # Server overwrites untrusted client path/size metadata in persisted history.
        history = app.state.history.load()
        saved_doc = history[0]["content"][1]
        assert saved_doc["source"] == {"type": "file", "value": pdf_meta["id"], "mimeType": "application/pdf"}
        assert saved_doc["metadata"]["path"] == pdf_meta["path"]
        assert saved_doc["metadata"]["size"] == len(_PDF)
        assert "JVBERi" not in (settings.workspace_path / "context.json").read_text(encoding="utf-8")

        # Model received path reference text only (B-2).
        user_prompt = llm.calls[0][-1]["content"]
        assert pdf_meta["path"] in str(user_prompt)
        assert "flyer.pdf" in str(user_prompt)

        # PWA message snapshot carries lightweight FileSource without base64.
        snapshot = client.get("/ag-ui/threads/main/messages").json()["messages"]
        assert snapshot[0]["content"][1]["source"]["type"] == "file"
        assert snapshot[0]["content"][1]["source"]["value"] == pdf_meta["id"]
