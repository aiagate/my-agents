import asyncio
import json
import signal
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import pytest
from flow_res import Ok
from pydantic import JsonValue

from my_agents.shell.store import Store
from tools.e2e_event_chat import (
    free_port,
    mock_handler,
    request,
    server_env,
    wait_until,
)
from tools.mcp_location_fixture import (
    LOCATION_AUTHORIZATION,
    Delivery,
    LocationEvents,
    Subscribe,
    location_fixture,
    send_webhook,
)


class _ResumableLocation(LocationEvents):
    def __init__(self, port: int, *, fail_refresh: bool) -> None:
        super().__init__(port)
        self.fail_refresh = fail_refresh
        self.first_delivered = Event()
        self.attempts: Queue[Subscribe] = Queue()
        self.calls = 0

    async def subscribe(
        self, _context: object, params: Subscribe
    ) -> dict[str, JsonValue]:
        self.calls += 1
        self.attempts.put(params)
        if self.fail_refresh and self.calls == 2:
            assert await asyncio.to_thread(self.first_delivered.wait, 10)
            raise RuntimeError("One transient subscription update failure")
        response = await super().subscribe(_context, params)
        response["cursor"] = params.cursor or "begin"
        if self.fail_refresh and self.calls == 1:
            response["refreshBefore"] = datetime.now(UTC).isoformat()
        return response

    def next_attempt(self, description: str) -> Subscribe:
        try:
            return self.attempts.get(timeout=5)
        except Empty:
            pytest.fail(f"No subscription request for {description}")

    def publish(self, delivery: Delivery, cursor: str, occurred_at: datetime) -> None:
        event = {
            "eventId": cursor,
            "name": "location.recorded",
            "timestamp": occurred_at.isoformat(),
            "data": {"tid": "IP", "latitude": 35.2},
            "cursor": cursor,
        }

        def send() -> int | None:
            status, _ = send_webhook(self.callback_port, delivery, cursor, event)
            return None if status == 503 else status

        assert wait_until(f"delivery of {cursor}", send) == 204


@contextmanager
def _agent_process(root: Path, port: int, env: dict[str, str]) -> Generator[None]:
    command = Path(sys.executable).with_name("my-agents")
    transcript = root / "acceptance-server.log"
    with (
        transcript.open("ab") as output,
        subprocess.Popen(
            [str(command)], cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT
        ) as process,
    ):

        def health() -> object | None:
            assert process.poll() is None, transcript.read_text()
            try:
                return request(port, "GET", "/health")[1]
            except OSError:
                return None

        try:
            assert wait_until("server health", health) == {
                "status": "ok",
                "service": "my-agents",
            }
            yield
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            assert process.returncode == 0, transcript.read_text()


@pytest.mark.parametrize("fail_refresh", [True, False], ids=["refresh", "restart"])
def test_mcp_observations_survive_subscription_interruption(
    tmp_path: Path, fail_refresh: bool
) -> None:
    port = free_port()
    provider = _ResumableLocation(port, fail_refresh=fail_refresh)
    release = Event()
    with (
        location_fixture(tmp_path, port, Event(), release, extension=provider) as (
            mcp_port,
            _,
            cert,
        ),
        ThreadingHTTPServer(
            ("127.0.0.1", 0), mock_handler(Event(), observe_only=True)
        ) as model,
    ):
        worker = Thread(target=model.serve_forever, daemon=True)
        worker.start()
        env = server_env(
            tmp_path,
            port,
            int(model.server_address[1]),
            {
                "SSL_CERT_FILE": str(cert),
                "MCP_SERVERS_JSON": json.dumps(
                    {
                        "location": {
                            "url": f"https://127.0.0.1:{mcp_port}/mcp",
                            "headers": {"Authorization": LOCATION_AUTHORIZATION},
                            "events": {
                                "name": "location.recorded",
                                "arguments": {"tid": "IP"},
                                "callback_url": "https://agent.example/mcp/webhooks/location",
                            },
                        }
                    }
                ),
            },
        )
        try:
            with _agent_process(tmp_path, port, env):
                first = provider.next_attempt("initial subscription")
                assert first.cursor is None
                provider.publish(first.delivery, "observation-1", datetime.now(UTC))
                provider.first_delivered.set()
                if fail_refresh:
                    provider.next_attempt("failed refresh")
                    retried = provider.next_attempt("retry after failed refresh")
                    provider.publish(
                        retried.delivery, "observation-2", datetime.now(UTC)
                    )
            if not fail_refresh:
                offline_observation_at = datetime.now(UTC)
                with _agent_process(tmp_path, port, env):
                    resumed = provider.next_attempt("restart")
                    assert resumed.cursor == "observation-1"
                    provider.publish(
                        resumed.delivery, "observation-2", offline_observation_at
                    )

            records = Store(tmp_path / "state.db").recent_records(limit=50)
            assert isinstance(records, Ok)
            assert sorted(
                record.external_id
                for record in records.value
                if record.source == "location" and record.external_id is not None
            ) == ["observation-1", "observation-2"]
        finally:
            provider.first_delivered.set()
            release.set()
            model.shutdown()
            worker.join()
