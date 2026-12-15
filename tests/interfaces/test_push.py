import base64
import json
from unittest.mock import patch

import pytest
import requests
from fastapi.testclient import TestClient
from py_vapid import Vapid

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


@pytest.mark.parametrize("subject", ["https://example.com:8443", "https://example.com/contact", "mailto:a@example.com"])
def test_subscription_and_encrypted_push(settings, subject):
    with TestClient(create_app(settings)) as client:
        sub = device(client)
        for _ in range(2):
            assert client.post("/api/push/subscriptions", json=sub).json() == []
    settings.push_subject = subject
    with TestClient(create_app(settings)) as client, patch("requests.Session.post") as post:
        assert device(client) == sub
        response = requests.Response()
        response.status_code = 201
        post.return_value = response
        assert client.post("/api/push/test", json=sub).status_code == 204
        post.assert_called_once()
        kwargs = post.call_args.kwargs
        assert kwargs["allow_redirects"] is False
        authorization = kwargs["headers"]["authorization"]
        assert Vapid.verify(authorization)
        assert authorization.endswith(",k=" + sub["keys"]["p256dh"])
        payload = authorization.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=="))
        assert claims["sub"] == subject
        assert claims["aud"] == "https://web.push.apple.com"
        assert kwargs["headers"]["content-encoding"] == "aes128gcm"
        assert client.request("DELETE", "/api/push/subscriptions", json=sub).status_code == 204
        assert client.post("/api/push/test", json=sub).status_code == 404
        post.assert_called_once()


@pytest.mark.parametrize("subject", ["https://example.com:99999", "http://example.com", "mailto:invalid"])
def test_invalid_contact_fails_before_delivery(settings, subject):
    from my_agents.interfaces.push import Push, Subscription

    with TestClient(create_app(settings)) as client, patch("requests.Session.post") as post:
        push = Push(settings.db_path, subject)
        assert not push.send(Subscription.model_validate(device(client)), "dummy", "test")
        post.assert_not_called()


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
                == 200
            )
        response = requests.Response()
        response.status_code = 410
        post.side_effect = [response, requests.Timeout()]
        await push.broadcast("completed", "test")
        assert post.call_count == 2
        post.side_effect = None
        post.return_value = response
        await push.broadcast("completed", "test")
        assert post.call_count == 3
        await push.broadcast("completed", "test")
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
            notify.assert_called_once_with("completed", "job")
            state.workers.on_status(job, "failed")
            notify.assert_called_with("failed", "job")
            pending = asyncio.create_task(state.approvals.request(CuaAction("job", "private")))
            while notify.call_count < 3:
                await asyncio.sleep(0.01)
            request_id = state.approvals.pending_requests()[0].request_id
            notify.assert_called_with("approval", request_id)
            state.approvals.resolve(request_id, False)
            assert not await pending


@pytest.mark.anyio
async def test_preferences_per_device_survive_upgrade_and_registration(settings):
    import sqlite3
    from contextlib import closing

    from my_agents.interfaces.push import Push

    with closing(sqlite3.connect(settings.db_path)) as db, db:
        db.execute("CREATE TABLE push_devices (endpoint TEXT PRIMARY KEY, subscription TEXT NOT NULL)")
        db.execute("INSERT INTO push_devices VALUES ('legacy', '{}')")

    push = Push(settings.db_path, settings.push_subject)
    with closing(sqlite3.connect(settings.db_path)) as db, db:
        assert db.execute("SELECT muted FROM push_devices").fetchone() == ("[]",)
        db.execute("DELETE FROM push_devices")
    with TestClient(create_app(settings)) as client:
        sub = device(client)
        other = {**sub, "endpoint": sub["endpoint"] + "2"}
        for device_info in (sub, other):
            assert client.post("/api/push/subscriptions", json=device_info).json() == []
        muted = ["completed", "failed"]
        assert client.put("/api/push/preferences", json={"sub": sub, "muted": muted}).status_code == 204
        assert client.post("/api/push/subscriptions", json=sub).json() == muted
        assert client.put("/api/push/preferences", json={"sub": sub, "muted": ["unknown"]}).status_code == 422
        with patch("my_agents.interfaces.push.webpush") as send:
            for kind, body in (
                ("approval", "承認が必要です"),
                ("completed", "作業が完了しました"),
                ("failed", "作業に失敗しました"),
            ):
                await push.broadcast(kind, "id")
                expected = {sub["endpoint"], other["endpoint"]} if kind == "approval" else {other["endpoint"]}
                assert {call.kwargs["subscription_info"]["endpoint"] for call in send.call_args_list} == expected
                assert json.loads(send.call_args.kwargs["data"]) == {"body": body, "tag": "id"}
                send.reset_mock()
            assert client.put("/api/push/preferences", json={"sub": sub, "muted": []}).status_code == 204
            await push.broadcast("completed", "id")
            assert send.call_count == 2


@pytest.mark.anyio
async def test_turn_notifications_by_source_and_outcome(settings):
    import asyncio
    from unittest.mock import call

    from models import ScriptedModel, reply

    from my_agents.events import HeartbeatEvent, McpNotificationEvent, ScheduledTaskEvent, WorkerCompletedEvent

    llm = ScriptedModel([reply("answer")] * 5 + [RuntimeError("private"), asyncio.CancelledError()])
    app = create_app(settings, llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app):
        session = app.state.session
        scheduled = ScheduledTaskEvent(job_id="daily", prompt="remind")
        heartbeat = HeartbeatEvent()
        mcp = McpNotificationEvent(source="fs", event_name="update", summary="updated")
        worker = WorkerCompletedEvent(task_id="job", kind="research", status="completed", summary="done")
        with patch("my_agents.interfaces.push.Push.notify") as notify:
            await session.run_turn("hi", turn_id="chat")
            for event in (scheduled, heartbeat, mcp, worker):
                await session.handle_event(event)
            with pytest.raises(RuntimeError):
                await session.run_turn("fail", turn_id="failed")
            with pytest.raises(asyncio.CancelledError):
                await session.run_turn("stop", turn_id="stopped")
            assert notify.call_args_list == [
                call("reply", "chat", "answer"),
                call("scheduled", scheduled.event_id, "answer"),
                call("proactive", heartbeat.event_id, "answer"),
                call("proactive", mcp.event_id, "answer"),
                call("error", "failed"),
                call("error", "stopped"),
            ]
            notify.reset_mock()
            session.on_finish(heartbeat, heartbeat.event_id, "")
            notify.assert_not_called()


@pytest.mark.anyio
async def test_visibility_and_previews_are_device_specific(settings):
    from fastapi import FastAPI

    from my_agents.interfaces.push import Push

    push = Push(settings.db_path, settings.push_subject)
    app = FastAPI()
    app.include_router(push.router())
    with TestClient(app) as client, patch.object(push, "send") as send:
        sub = device(client)
        other = {**sub, "endpoint": sub["endpoint"] + "2"}
        url = "/api/push/subscriptions?settings=true"
        assert client.post(url, json=sub).json() == {"muted": [], "display": {"hide_visible": True, "preview": False}}
        client.post(url, json=other)
        prefs = {"sub": other, "muted": ["error"], "display": {"hide_visible": False, "preview": True}}
        assert client.put("/api/push/preferences", json=prefs).status_code == 204
        assert client.post(url, json=other).json()["display"] == prefs["display"]

        def visible(device, tab, value):
            data = {"sub": device, "tab": tab, "visible": value}
            assert client.post("/api/push/visibility", json=data).status_code == 204

        visible(sub, "one", True)
        visible(sub, "two", True)
        visible(sub, "one", False)
        visible(other, "three", True)
        await push.broadcast("reply", "id", "private")
        send.assert_called_once()
        assert send.call_args.args[0].endpoint == other["endpoint"]
        assert send.call_args.args[1] == "private"
        send.reset_mock()
        await push.broadcast("error", "id")
        send.assert_not_called()
        visible(sub, "two", False)
        await push.broadcast("reply", "id", "private")
        assert {c.args[0].endpoint: c.args[1] for c in send.call_args_list} == {
            sub["endpoint"]: "チャットの返信が届きました",
            other["endpoint"]: "private",
        }
        send.reset_mock()
        visible(sub, "one", True)
        with patch("my_agents.interfaces.push.monotonic", return_value=float("inf")):
            await push.broadcast("error", "id")
        send.assert_called_once()
