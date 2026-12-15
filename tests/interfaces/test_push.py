import base64
from unittest.mock import patch

import pytest
import requests
from fastapi.testclient import TestClient

from my_agents.config import Settings
from my_agents.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(
        workspace_path=tmp_path / "work",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "test.db",
        push_subject="https://example.com",
    )


def device(client):
    return {
        "endpoint": "https://web.push.apple.com/test",
        "keys": {
            "p256dh": client.get("/api/push/key").json()["key"],
            "auth": base64.urlsafe_b64encode(bytes(16)).decode().rstrip("="),
        },
    }


def test_subscription_and_encrypted_push(settings):
    with TestClient(create_app(settings)) as client:
        sub = device(client)
        for _ in range(2):
            assert client.post("/api/push/subscriptions", json=sub).status_code == 204
    with TestClient(create_app(settings)) as client, patch("requests.Session.post") as post:
        assert device(client) == sub
        response = requests.Response()
        response.status_code = 201
        post.return_value = response
        assert client.post("/api/push/test", json=sub).status_code == 204
        post.assert_called_once()
        kwargs = post.call_args.kwargs
        assert kwargs["allow_redirects"] is False
        assert kwargs["headers"]["authorization"].startswith("vapid ")
        assert kwargs["headers"]["content-encoding"] == "aes128gcm"
        assert client.request("DELETE", "/api/push/subscriptions", json=sub).status_code == 204
        assert client.post("/api/push/test", json=sub).status_code == 404
        post.assert_called_once()


def test_reject_invalid_destination(settings):
    with TestClient(create_app(settings)) as client:
        sub = device(client)
        for url in (
            "https://127.0.0.1/x",
            "https://fcm.googleapis.com@evil.example/x",
            "http://web.push.apple.com/test",
        ):
            assert client.post("/api/push/subscriptions", json={**sub, "endpoint": url}).status_code == 422
        assert (
            client.post("/api/push/subscriptions", json=sub, headers={"Origin": "https://evil.example"}).status_code
            == 403
        )


@pytest.mark.anyio
async def test_expired_device_removed_and_failure_isolated(settings):
    from my_agents.interfaces.push import Push

    push = Push(settings.db_path, settings.push_subject)
    with TestClient(create_app(settings)) as client, patch("requests.Session.post") as post:
        sub = device(client)
        for suffix in ("1", "2"):
            assert (
                client.post("/api/push/subscriptions", json={**sub, "endpoint": sub["endpoint"] + suffix}).status_code
                == 204
            )
        response = requests.Response()
        response.status_code = 410
        post.side_effect = [response, requests.Timeout()]
        await push.broadcast("test", "test")
        assert post.call_count == 2
        post.side_effect = None
        post.return_value = response
        await push.broadcast("test", "test")
        assert post.call_count == 3
        await push.broadcast("test", "test")
        assert post.call_count == 3


@pytest.mark.anyio
async def test_approval_and_worker_notifications_exclude_content(settings):
    import asyncio

    from my_agents.execution import CuaAction

    app = create_app(settings, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        state = app.state
        with patch("my_agents.interfaces.push.Push.notify") as notify:
            job = await state.workers.jobs.create_job("job", "research", {"prompt": "private"})
            state.workers.on_status(job, "running")
            notify.assert_not_called()
            state.workers.on_status(job, "completed")
            notify.assert_called_once_with("作業が完了しました", "job")
            state.workers.on_status(job, "failed")
            notify.assert_called_with("作業に失敗しました", "job")
            pending = asyncio.create_task(state.approvals.request(CuaAction("job", "private")))
            while notify.call_count < 3:
                await asyncio.sleep(0.01)
            request_id = state.approvals.pending_requests()[0].request_id
            notify.assert_called_with("承認が必要です", request_id)
            state.approvals.resolve(request_id, False)
            assert not await pending
