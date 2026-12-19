"""Optional diagnostics. Never send request data or exception messages."""

import asyncio
import json
import logging
import traceback
from datetime import UTC, datetime
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).parent


def _post(webhook: Path, kind: str) -> None:
    url = urlsplit(webhook.read_text().strip())
    if url.scheme != "https" or not url.hostname:
        raise ValueError("HTTPS webhook required")
    connection = HTTPSConnection(url.hostname, url.port, timeout=10)
    try:
        target = url.path + (f"?{url.query}" if url.query else "")
        connection.request("POST", target, json.dumps({"kind": kind}), {"Content-Type": "application/json"})
        if not 200 <= connection.getresponse().status < 300:
            raise OSError("webhook rejected")
    finally:
        connection.close()


class ErrorReporter:
    def __init__(self, webhook: Path | None, log: Path):
        self.webhook = webhook
        self.log = log
        self.tasks: set[asyncio.Task] = set()

    def report(self, kind: str, exc: BaseException | None = None) -> None:
        if self.webhook is None:
            return
        try:
            task = asyncio.create_task(self._deliver(self.webhook, kind, exc))
        except Exception:
            _LOG.warning("Error report could not be scheduled")
            return
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _deliver(self, webhook: Path, kind: str, exc: BaseException | None) -> None:
        event = {"time": datetime.now(UTC).isoformat(), "kind": kind}
        if exc is not None:
            event["exception"] = type(exc).__name__
            event["frames"] = " ".join(
                f"{file.relative_to(_ROOT)}:{line}"
                for frame, line in traceback.walk_tb(exc.__traceback__)
                if (file := Path(frame.f_code.co_filename)).is_relative_to(_ROOT)
            )
        try:
            with self.log.open("a", encoding="utf-8") as log:
                print(json.dumps(event), file=log)
        except OSError:
            _LOG.warning("Could not record error event")
        try:
            await asyncio.to_thread(_post, webhook, kind)
        except Exception:
            _LOG.warning("Error webhook delivery failed")
