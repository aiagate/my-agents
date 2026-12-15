"""Web Push for the devices of the single user."""

import asyncio
import base64
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit

import requests
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import APIRouter, Body, HTTPException
from py_vapid import Vapid
from pydantic import BaseModel, HttpUrl, StrictBool, ValidationError, field_validator
from pywebpush import WebPushException, webpush

from my_agents.events import Event, HeartbeatEvent, McpNotificationEvent, ScheduledTaskEvent, WorkerCompletedEvent

_LOG = logging.getLogger(__name__)
# Browser-provided endpoints become outbound requests from the agent host.
_PUSH_HOSTS = {"web.push.apple.com", "fcm.googleapis.com", "updates.push.services.mozilla.com"}


type PushKind = Literal["approval", "completed", "failed", "reply", "scheduled", "proactive", "error"]
_MESSAGES: dict[PushKind, str] = {
    "reply": "チャットの返信が届きました",
    "scheduled": "リマインダー・定時タスクのお知らせがあります",
    "proactive": "エージェントから連絡があります",
    "error": "処理が失敗または中断しました",
    "approval": "承認が必要です",
    "completed": "作業が完了しました",
    "failed": "作業に失敗しました",
}


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _https_contact(subject: str) -> bool:
    if not subject.lower().startswith("https://"):
        return False
    try:
        url = HttpUrl(subject)
    except ValidationError:
        return False
    return url.username is None and url.password is None


class DisplayOptions(BaseModel):
    hide_visible: StrictBool = True
    preview: StrictBool = False


class Keys(BaseModel):
    auth: str
    p256dh: str

    @field_validator("auth", "p256dh")
    @classmethod
    def validate_key(cls, value: str, info) -> str:
        raw = base64.b64decode(value.encode() + b"=" * (-len(value) % 4), altchars=b"-_", validate=True)
        if info.field_name == "p256dh":
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)
        elif len(raw) != 16:
            raise ValueError("invalid auth secret")
        return value


class Subscription(BaseModel):
    endpoint: str
    keys: Keys

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "https" or url.netloc not in _PUSH_HOSTS or not url.path.startswith("/"):
            raise ValueError("unsupported push service")
        return value


class PushSession(requests.Session):
    def post(self, url, data=None, json=None, **kwargs):
        kwargs["allow_redirects"] = False
        return super().post(url, data=data, json=json, **kwargs)


class Push:
    def __init__(self, path: Path, subject: str):
        self.path = path
        self.subject = subject
        self.visible: dict[tuple[str, str], float] = {}
        self.tasks: set[asyncio.Task] = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS push_devices (endpoint TEXT PRIMARY KEY, subscription TEXT NOT NULL)"
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(push_devices)")}
            if "display" not in columns:
                db.execute("ALTER TABLE push_devices ADD COLUMN display TEXT NOT NULL DEFAULT '{}'")
            if "muted" not in columns:
                db.execute("ALTER TABLE push_devices ADD COLUMN muted TEXT NOT NULL DEFAULT '[]'")
            db.execute("CREATE TABLE IF NOT EXISTS push_key (id INTEGER PRIMARY KEY, secret BLOB NOT NULL)")
            key = ec.generate_private_key(ec.SECP256R1())
            secret = key.private_numbers().private_value.to_bytes(32)
            db.execute("INSERT OR IGNORE INTO push_key VALUES (1, ?)", (secret,))
            secret = db.execute("SELECT secret FROM push_key WHERE id=1").fetchone()[0]
        private = ec.derive_private_key(int.from_bytes(secret), ec.SECP256R1())
        # py-vapid 1.9.6 rejects HTTPS contacts with ports or paths. Validate those
        # URLs here and sign the original sub, keeping strict checks for mailto.
        self._vapid = Vapid(private_key=private, conf={"no-strict": _https_contact(subject)})
        self.public_key = _encode(private.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint))

    def remove(self, sub: Subscription):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM push_devices WHERE subscription=?", (sub.model_dump_json(),))

    def send(self, sub: Subscription, body: str, tag: str) -> bool:
        try:
            with PushSession() as session:
                webpush(
                    subscription_info=sub.model_dump(),
                    data=json.dumps({"body": body, "tag": tag}),
                    vapid_private_key=self._vapid,
                    vapid_claims={"sub": self.subject},
                    requests_session=session,
                    timeout=10,
                    ttl=300,
                )
            _LOG.info("Push service accepted notification")
            return True
        except WebPushException as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (404, 410):
                self.remove(sub)
            _LOG.warning("Push rejected (HTTP %s)", status)
        except Exception as exc:
            _LOG.warning("Push failed (%s)", type(exc).__name__)
        return False

    def turn_finished(self, event: Event | None, tag: str, result: str | None):
        # Worker status already has a notification, including when its follow-up turn fails.
        if isinstance(event, WorkerCompletedEvent):
            return
        if result is None:
            self.notify("error", tag)
        elif result.strip():
            kind: PushKind = "reply"
            if isinstance(event, ScheduledTaskEvent):
                kind = "scheduled"
            elif isinstance(event, (HeartbeatEvent, McpNotificationEvent)):
                kind = "proactive"
            self.notify(kind, tag, result)

    async def broadcast(self, kind: PushKind, tag: str, text: str = ""):
        try:
            now = monotonic()
            visible = {device for (device, _), expiry in self.visible.items() if expiry > now}
            deliveries = []
            with closing(sqlite3.connect(self.path)) as db:
                for subscription, muted, display in db.execute("SELECT subscription, muted, display FROM push_devices"):
                    options = DisplayOptions.model_validate_json(display)
                    if kind in json.loads(muted) or (options.hide_visible and subscription in visible):
                        continue
                    sub = Subscription.model_validate_json(subscription)
                    body = _MESSAGES[kind]
                    if options.preview and text:
                        # Keep escaped UTF-8 JSON inside the Web Push payload budget.
                        body = text.strip()[:240]
                    deliveries.append((sub, body))
            await asyncio.gather(*(asyncio.to_thread(self.send, sub, body, tag) for sub, body in deliveries))
        except Exception as exc:
            _LOG.warning("Push dispatch failed (%s)", type(exc).__name__)

    def notify(self, kind: PushKind, tag: str, text: str = ""):
        task = asyncio.create_task(self.broadcast(kind, tag, text))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def router(self) -> APIRouter:
        router = APIRouter(prefix="/api/push")

        @router.get("/key")
        async def key():
            return {"key": self.public_key}

        @router.post("/subscriptions")
        def subscribe(sub: Subscription, settings: bool = False):
            with closing(sqlite3.connect(self.path)) as db, db:
                row = db.execute(
                    "INSERT INTO push_devices (endpoint, subscription) VALUES (?, ?) "
                    "ON CONFLICT(endpoint) DO UPDATE SET subscription=excluded.subscription RETURNING muted, display",
                    (sub.endpoint, sub.model_dump_json()),
                ).fetchone()
                muted = json.loads(row[0])
                if settings:
                    return {"muted": muted, "display": DisplayOptions.model_validate_json(row[1])}
                return muted

        @router.post("/visibility", status_code=204)
        async def visibility(sub: Subscription, tab: str = Body(), visible: bool = Body()):
            # Each visible tab renews every 30s. Expire stale tabs if a browser is killed.
            now = monotonic()
            self.visible = {key: expiry for key, expiry in self.visible.items() if expiry > now}
            key = (sub.model_dump_json(), tab)
            if visible:
                self.visible[key] = now + 60
            else:
                self.visible.pop(key, None)

        @router.put("/preferences", status_code=204)
        def preferences(sub: Subscription, muted: list[PushKind], display: DisplayOptions | None = None):
            with closing(sqlite3.connect(self.path)) as db, db:
                result = db.execute(
                    "UPDATE push_devices SET muted=?, display=COALESCE(?, display) WHERE subscription=?",
                    (json.dumps(muted), display.model_dump_json() if display else None, sub.model_dump_json()),
                )
                if not result.rowcount:
                    raise HTTPException(404, "Device not registered")

        @router.delete("/subscriptions", status_code=204)
        def unsubscribe(sub: Subscription):
            self.remove(sub)

        @router.post("/test", status_code=204)
        async def test(sub: Subscription):
            with closing(sqlite3.connect(self.path)) as db:
                if not db.execute(
                    "SELECT 1 FROM push_devices WHERE subscription=?", (sub.model_dump_json(),)
                ).fetchone():
                    raise HTTPException(404, "Device not registered")
            await asyncio.sleep(5)
            if not await asyncio.to_thread(self.send, sub, "テスト通知が届きました", "test"):
                raise HTTPException(502, "Push delivery failed")

        return router
