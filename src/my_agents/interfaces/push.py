"""Web Push for the devices of the single user."""

import asyncio
import base64
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import requests
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator
from pywebpush import WebPushException, webpush

_LOG = logging.getLogger(__name__)
# Browser-provided endpoints become outbound requests from the agent host.
_PUSH_HOSTS = {"web.push.apple.com", "fcm.googleapis.com", "updates.push.services.mozilla.com"}


type PushKind = Literal["approval", "completed", "failed"]
_MESSAGES: dict[PushKind, str] = {
    "approval": "承認が必要です",
    "completed": "作業が完了しました",
    "failed": "作業に失敗しました",
}


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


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
        self.tasks: set[asyncio.Task] = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS push_devices (endpoint TEXT PRIMARY KEY, subscription TEXT NOT NULL)"
            )
            if "muted" not in {row[1] for row in db.execute("PRAGMA table_info(push_devices)")}:
                db.execute("ALTER TABLE push_devices ADD COLUMN muted TEXT NOT NULL DEFAULT '[]'")
            db.execute("CREATE TABLE IF NOT EXISTS push_key (id INTEGER PRIMARY KEY, secret BLOB NOT NULL)")
            key = ec.generate_private_key(ec.SECP256R1())
            secret = key.private_numbers().private_value.to_bytes(32)
            db.execute("INSERT OR IGNORE INTO push_key VALUES (1, ?)", (secret,))
            secret = db.execute("SELECT secret FROM push_key WHERE id=1").fetchone()[0]
        self._secret = _encode(secret)
        public = ec.derive_private_key(int.from_bytes(secret), ec.SECP256R1()).public_key()
        self.public_key = _encode(public.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint))

    def remove(self, sub: Subscription):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM push_devices WHERE subscription=?", (sub.model_dump_json(),))

    def send(self, sub: Subscription, body: str, tag: str) -> bool:
        try:
            with PushSession() as session:
                webpush(
                    subscription_info=sub.model_dump(),
                    data=json.dumps({"body": body, "tag": tag}),
                    vapid_private_key=self._secret,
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

    async def broadcast(self, kind: PushKind, tag: str):
        try:
            with closing(sqlite3.connect(self.path)) as db:
                devices = [
                    Subscription.model_validate_json(subscription)
                    for subscription, muted in db.execute("SELECT subscription, muted FROM push_devices")
                    if kind not in json.loads(muted)
                ]
            await asyncio.gather(*(asyncio.to_thread(self.send, sub, _MESSAGES[kind], tag) for sub in devices))
        except Exception as exc:
            _LOG.warning("Push dispatch failed (%s)", type(exc).__name__)

    def notify(self, kind: PushKind, tag: str):
        task = asyncio.create_task(self.broadcast(kind, tag))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def router(self) -> APIRouter:
        router = APIRouter(prefix="/api/push")

        @router.get("/key")
        async def key():
            return {"key": self.public_key}

        @router.post("/subscriptions")
        def subscribe(sub: Subscription):
            with closing(sqlite3.connect(self.path)) as db, db:
                row = db.execute(
                    "INSERT INTO push_devices (endpoint, subscription) VALUES (?, ?) "
                    "ON CONFLICT(endpoint) DO UPDATE SET subscription=excluded.subscription RETURNING muted",
                    (sub.endpoint, sub.model_dump_json()),
                ).fetchone()
                return json.loads(row[0])

        @router.put("/preferences", status_code=204)
        def preferences(sub: Subscription, muted: list[PushKind]):
            with closing(sqlite3.connect(self.path)) as db, db:
                result = db.execute(
                    "UPDATE push_devices SET muted=? WHERE subscription=?",
                    (json.dumps(muted), sub.model_dump_json()),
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
