import asyncio
import importlib
import json
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from threading import Event
from unittest.mock import patch
from urllib.parse import quote

import httpx2
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server import FastMCP
from fastmcp.server.extensions import MethodBinding, ServerExtension
from flow_res import Err, Ok, Result
from mcp.shared.exceptions import MCPError
from mcp.types import PaginatedRequestParams, RequestParams
from pydantic import HttpUrl, JsonValue
from starlette.testclient import TestClient

from my_agents.core.types import (
    DEFAULT_TIMELINE_LIMIT,
    AppError,
    AppErrorKind,
    CharacterDecision,
    RecordKind,
    SecretStr,
    TimelineItem,
    TimelineKind,
)
from my_agents.shell.engine import CharacterEngine, ScheduleReflection, StartTool
from my_agents.shell.logger import IAppLogger, JsonlLogger, LogEntry, LogLevel
from my_agents.shell.mcp import HttpMcpServer, McpEventSubscription
from my_agents.shell.mcp_events import EVENTS_EXTENSION, McpEventReceiver
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.push import PushSubscription, WebPushService
from my_agents.shell.references import RecordId, References
from my_agents.shell.server import create_app, main, serve
from my_agents.shell.settings import Settings, load_settings
from my_agents.shell.store import Store

_TIMELINE_KEYS = {
    "kind",
    "content",
    "created_at",
    "item_id",
    "event_id",
    "origin",
}

_STREAM_NAME = "_stream"

_ENV = {
    "LLM_MODEL": "gpt-4o-mini",
    "LLM_API_KEY": "sk-test-key",
    "DATA_DIR": "/tmp/my-agents-server-test",
}


def _b64url(value: bytes) -> str:
    return urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _valid_keys() -> dict[str, str]:
    key = ec.generate_private_key(ec.SECP256R1())
    p256dh = _b64url(
        key.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )
    )
    return {"p256dh": p256dh, "auth": _b64url(b"0123456789abcdef")}


@dataclass
class _SpyLogger(IAppLogger):
    entries: list[LogEntry] = field(default_factory=list)
    closed: bool = False

    def log(self, entry: LogEntry) -> None:
        self.entries.append(entry)

    def close(self) -> None:
        self.closed = True


class _FakeLlm:
    def __init__(self) -> None:
        self.start_result: Result[None, AppError] = Ok(None)
        self.decision: Result[CharacterDecision, AppError] = Ok(
            CharacterDecision(speech="server reply")
        )
        self.release: Event | None = None
        self.entered = Event()

    async def start(self) -> Result[None, AppError]:
        return self.start_result

    async def aclose(self) -> None:
        return None

    async def decide(
        self,
        prompt: str,
        instructions: str,
        start_tool: StartTool,
        _schedule_reflection: ScheduleReflection | None,
        _references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        del instructions, start_tool
        current = prompt.rsplit("Current stimulus:\n", maxsplit=1)[-1]
        if "first user message" in current and self.release is not None:
            self.entered.set()
            assert await asyncio.to_thread(self.release.wait, 5)
        if "server test user message" in current or "first user message" in current:
            return self.decision
        return Ok(CharacterDecision())

    async def remember(
        self, prompt: str, instructions: str, _references: References[RecordId]
    ) -> Result[str, AppError]:
        del prompt, instructions
        return Ok("Done.")


class _FaultStore(Store):
    def __init__(
        self,
        db_path: Path,
        *,
        failures: dict[str, AppError] | None = None,
    ) -> None:
        super().__init__(db_path)
        self.failures: dict[str, AppError] = dict(failures or {})

    def list_timeline(
        self,
        *,
        limit: int = DEFAULT_TIMELINE_LIMIT,
        after_id: str | None = None,
        before_id: str | None = None,
    ) -> Result[tuple[TimelineItem, ...], AppError]:
        failure = self.failures.get("list_timeline")
        if failure is not None:
            return Err(failure)
        return super().list_timeline(
            limit=limit, after_id=after_id, before_id=before_id
        )

    def upsert_push_subscription(
        self, subscription: PushSubscription
    ) -> Result[None, AppError]:
        failure = self.failures.get("upsert_push_subscription")
        if failure is not None:
            return Err(failure)
        return super().upsert_push_subscription(subscription)

    def delete_push_subscription(self, endpoint: str) -> Result[bool, AppError]:
        failure = self.failures.get("delete_push_subscription")
        if failure is not None:
            return Err(failure)
        return super().delete_push_subscription(endpoint)


def _build_engine(
    tmp_path: Path,
    *,
    http_client: httpx2.AsyncClient | None = None,
    store: _FaultStore | None = None,
    **overrides: str,
):
    loaded = load_settings(
        env={
            "DATA_DIR": str(tmp_path),
            **overrides,
        }
    )
    assert isinstance(loaded, Ok)
    settings = loaded.value
    resolved_store = store or _FaultStore(settings.db_path)
    llm = _FakeLlm()
    logger = _SpyLogger()
    push = WebPushService.from_settings(
        settings, store=resolved_store, logger=logger, http_client=http_client
    )
    assert isinstance(push, Ok)
    engine = CharacterEngine(
        resolved_store,
        MemoryWorkspace(settings.memory_dir),
        llm,
        settings,
        logger,
        clock=lambda: datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        proactive_channel=push.value.channel,
    )
    return engine, push.value, resolved_store, llm, logger


def _assert_error(
    response,
    *,
    status: int,
    error: str,
    message_contains: str | None = None,
) -> None:
    assert response.status_code == status
    body = response.json()
    assert body["error"] == error
    if message_contains is None:
        assert "message" not in body
    else:
        assert message_contains in body["message"]


def test_health_index_and_single_chat(tmp_path: Path) -> None:
    engine, push, _store, _llm, _logger = _build_engine(tmp_path)
    with TestClient(create_app(engine, push)) as client:
        assert client.get("/health").json() == {"status": "ok", "service": "my-agents"}
        _assert_error(
            client.get("/"),
            status=HTTPStatus.NOT_FOUND,
            error="web_ui_not_built",
            message_contains="Web UI is not built",
        )

        for method, path in (
            ("POST", "/events"),
            ("GET", "/events/old"),
            ("GET", "/conversations"),
            ("GET", "/context"),
            ("GET", "/memory"),
            ("GET", "/memory/audit"),
            ("POST", "/memory/reindex"),
            ("POST", "/reset"),
        ):
            assert client.request(method, path).status_code == HTTPStatus.NOT_FOUND

        accepted = client.post("/chat", json={"message": "hello"})
        assert accepted.status_code == HTTPStatus.ACCEPTED
        receipt = accepted.json()
        assert set(receipt) == {"message_id"}

        _assert_error(
            client.post("/chat", json={"message": " "}),
            status=HTTPStatus.UNPROCESSABLE_ENTITY,
            error="validation",
            message_contains="must not be empty",
        )

        timeline = client.get("/timeline")
        assert timeline.status_code == HTTPStatus.OK
        items = timeline.json()["items"]
        assert all(set(item) == _TIMELINE_KEYS for item in items)
        user_item = next(
            item for item in items if item["item_id"] == receipt["message_id"]
        )
        assert (user_item["kind"], user_item["origin"], user_item["content"]) == (
            "turn",
            "user",
            "hello",
        )


def test_timeline_pages_stay_ordered_when_new_records_arrive(tmp_path: Path) -> None:
    engine, push, store, _llm, _logger = _build_engine(tmp_path)
    now = datetime(2026, 5, 1, tzinfo=UTC)

    def append(kind: RecordKind, content: str) -> str:
        result = store.append_record(
            kind,
            source="test",
            name="test",
            content=content,
            occurred_at=now,
            received_at=now,
        )
        assert isinstance(result, Ok)
        return result.value[0].record_id

    visible = [append(RecordKind.USER, str(index)) for index in range(53)]
    append(RecordKind.OBSERVATION, "hidden")
    with TestClient(create_app(engine, push)) as client:
        latest = client.get("/timeline").json()
        assert [item["item_id"] for item in latest["items"]] == visible[-50:]
        assert latest["next_before"] == visible[3]
        append(RecordKind.REACTION, "👍")

        previous = client.get(
            "/timeline", params={"before": latest["next_before"], "limit": 2}
        ).json()
        assert [item["item_id"] for item in previous["items"]] == visible[1:3]
        assert previous["next_before"] == visible[1]

        oldest = client.get(
            "/timeline", params={"before": previous["next_before"]}
        ).json()
        assert [item["item_id"] for item in oldest["items"]] == visible[:1]
        assert oldest["next_before"] is None
        assert client.get("/timeline", params={"before": visible[0]}).json() == {
            "items": [],
            "next_before": None,
        }
        assert client.get("/timeline?limit=0").json() == {
            "items": [],
            "next_before": None,
        }


def test_http_validation_errors_and_large_bodies(tmp_path: Path) -> None:
    engine, push, _store, _llm, _logger = _build_engine(tmp_path)
    with TestClient(create_app(engine, push)) as client:
        _assert_error(
            client.post("/chat", content=b"{"),
            status=HTTPStatus.BAD_REQUEST,
            error="invalid_json",
        )
        _assert_error(
            client.post("/chat", content=b"\xff"),
            status=HTTPStatus.BAD_REQUEST,
            error="invalid_json",
        )
        _assert_error(
            client.post("/chat", content=b"[]"),
            status=HTTPStatus.BAD_REQUEST,
            error="body_must_be_object",
        )
        assert (
            client.post("/chat", json={"message": "x" * (70 * 1024)}).status_code
            == HTTPStatus.ACCEPTED
        )
        _assert_error(
            client.post("/chat", json={"message": 123}),
            status=HTTPStatus.UNPROCESSABLE_ENTITY,
            error="message_required",
        )
        _assert_error(
            client.get("/timeline?limit=bad"),
            status=HTTPStatus.BAD_REQUEST,
            error="invalid_limit",
        )
        _assert_error(
            client.get("/timeline", params={"limit": 2**63 - 1}),
            status=HTTPStatus.BAD_REQUEST,
            error="invalid_limit",
        )
        _assert_error(
            client.get("/timeline?before=invalid"),
            status=HTTPStatus.BAD_REQUEST,
            error="invalid_before",
        )


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (AppErrorKind.VALIDATION, HTTPStatus.UNPROCESSABLE_ENTITY),
        (AppErrorKind.NOT_FOUND, HTTPStatus.NOT_FOUND),
        (AppErrorKind.CONFLICT, HTTPStatus.CONFLICT),
        (AppErrorKind.STORAGE, HTTPStatus.INTERNAL_SERVER_ERROR),
        (AppErrorKind.LLM, HTTPStatus.BAD_GATEWAY),
    ],
)
def test_every_app_error_kind_maps_to_status_and_body(
    tmp_path: Path, kind: AppErrorKind, status: int
) -> None:
    engine, push, store, _llm, _logger = _build_engine(tmp_path)
    store.failures["list_timeline"] = AppError(kind, f"{kind.value} boom")

    with TestClient(create_app(engine, push)) as client:
        response = client.get("/timeline")

    _assert_error(
        response,
        status=status,
        error=kind.value,
        message_contains=f"{kind.value} boom",
    )


def test_stream_accepts_second_message_during_a_decision(tmp_path: Path) -> None:
    engine, push, _store, llm, _logger = _build_engine(tmp_path)
    release = Event()
    llm.release = release
    with (
        TestClient(create_app(engine, push)) as client,
        client.stream("GET", "/stream") as response,
    ):
        assert response.status_code == HTTPStatus.OK
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = response.iter_lines()
        assert next(lines) == "retry: 3000"
        try:
            first = client.post("/chat", json={"message": "first user message"})
            assert first.status_code == HTTPStatus.ACCEPTED
            assert llm.entered.wait(5)
            second = client.post("/chat", json={"message": "second user message"})
            assert second.status_code == HTTPStatus.ACCEPTED
            items = client.get("/timeline").json()["items"]
            assert [
                (item["item_id"], item["content"])
                for item in items
                if item["origin"] == "user"
            ] == [
                (first.json()["message_id"], "first user message"),
                (second.json()["message_id"], "second user message"),
            ]
        finally:
            release.set()
        frames = _data_items(lines, 3)
        assert [item["content"] for item in frames] == [
            "first user message",
            "second user message",
            "server reply",
        ]


def test_decision_error_is_reported_after_acceptance(tmp_path: Path) -> None:
    engine, push, _store, llm, _logger = _build_engine(tmp_path)
    llm.decision = Err(AppError(AppErrorKind.LLM, "reply failed"))
    with (
        TestClient(create_app(engine, push)) as client,
        client.stream("GET", "/stream") as response,
    ):
        lines = response.iter_lines()
        assert next(lines) == "retry: 3000"
        accepted = client.post("/chat", json={"message": "server test user message"})
        assert accepted.status_code == HTTPStatus.ACCEPTED

        user, error = _data_items(lines, 2)
        assert user["item_id"] == accepted.json()["message_id"]
        assert error["kind"] == "error"
        assert "reply failed" in str(error["content"])
        assert error in client.get("/timeline").json()["items"]


def test_mcp_webhook_routes_only_configured_sources_and_reports_failure(
    tmp_path: Path,
) -> None:
    engine, push, store, _llm, _logger = _build_engine(tmp_path)
    receiver = McpEventReceiver(
        HttpMcpServer("location", SecretStr("https://location.example/mcp")),
        McpEventSubscription(
            name="location.recorded",
            callback_url=HttpUrl("https://agent.example/mcp/webhooks/location"),
        ),
        engine.ingest_observation,
        engine.report_error,
        store=store,
    )
    app = create_app(engine, push, mcp_receivers={"location": receiver})
    retried = Event()
    subscribed = Event()
    attempts_after_failure = 0

    async def reconnect(*, on_subscribed: Callable[[], None]) -> None:
        nonlocal attempts_after_failure
        attempts_after_failure += 1
        if attempts_after_failure == 1:
            raise RuntimeError("provider still unavailable")
        if attempts_after_failure == 2:
            on_subscribed()
            subscribed.set()
            raise RuntimeError("provider failed after recovery")
        retried.set()

    with (
        patch.object(
            receiver, "run", side_effect=RuntimeError("provider unavailable")
        ) as run,
        TestClient(app) as client,
    ):
        assert client.post("/mcp/webhooks/unknown").status_code == HTTPStatus.NOT_FOUND
        assert (
            client.post(
                "/mcp/webhooks/location", content=b"x" * (70 * 1024)
            ).status_code
            == HTTPStatus.BAD_REQUEST
        )
        assert (
            client.post("/mcp/webhooks/location").status_code == HTTPStatus.BAD_REQUEST
        )
        assert client.get("/health").status_code == HTTPStatus.OK
        with client.stream(
            "GET", "/stream?since=00000000-0000-7000-8000-000000000000"
        ) as response:
            (error,) = _data_items(response.iter_lines(), 1)
        assert error["kind"] == "error"
        assert (
            error["content"]
            == "MCP Events subscription for location failed: provider unavailable"
        )
        run.side_effect = reconnect
        assert subscribed.wait(timeout=5)
        assert retried.wait(timeout=2.5)


@pytest.mark.anyio
async def test_mcp_subscription_failure_redacts_webhook_secret_from_logs_and_timeline(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    store = Store(settings.db_path)
    logger = JsonlLogger.open(tmp_path / "app.jsonl")
    captured: list[str] = []
    secret = ""

    class Delivery(RequestParams):
        mode: str
        url: HttpUrl
        secret: SecretStr

    class Subscribe(RequestParams):
        name: str
        arguments: dict[str, JsonValue]
        delivery: Delivery
        cursor: str | None = None

    class SubscriptionFailure(ServerExtension):
        identifier = EVENTS_EXTENSION

        def methods(self) -> tuple[MethodBinding, ...]:
            return (
                MethodBinding("events/list", PaginatedRequestParams, self.list_events),
                MethodBinding("events/subscribe", Subscribe, self.subscribe),
            )

        async def list_events(
            self, _context: object, _params: PaginatedRequestParams
        ) -> dict[str, JsonValue]:
            return {
                "resultType": "complete",
                "events": [
                    {
                        "name": "location.recorded",
                        "delivery": ["webhook"],
                        "inputSchema": {"type": "object"},
                        "payloadSchema": {"type": "object"},
                    }
                ],
            }

        async def subscribe(
            self, _context: object, params: Subscribe
        ) -> dict[str, JsonValue]:
            nonlocal secret
            secret = params.delivery.secret.get_secret_value()
            captured.append(secret)
            raise MCPError(code=-32000, message=f"rejected secret {secret}")

    provider = FastMCP("mock-location")
    provider.add_extension(SubscriptionFailure())
    provider_app = provider.http_app(stateless_http=True, json_response=True)

    def client_factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **_kwargs: object,
    ) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=provider_app),
            headers=headers,
            timeout=timeout,
            auth=auth,
        )

    try:
        push_result = WebPushService.from_settings(settings, store=store, logger=logger)
        assert isinstance(push_result, Ok)
        push = push_result.value
        engine = CharacterEngine(
            store,
            MemoryWorkspace(settings.memory_dir),
            _FakeLlm(),
            settings,
            logger,
            clock=lambda: datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
            proactive_channel=push.channel,
        )
        receiver = McpEventReceiver(
            HttpMcpServer("location", SecretStr("https://mock.example/mcp")),
            McpEventSubscription(
                name="location.recorded",
                callback_url=HttpUrl("https://agent.example/mcp/webhooks/location"),
            ),
            engine.ingest_observation,
            engine.report_error,
            store=store,
        )
        app = create_app(engine, push, mcp_receivers={"location": receiver})
        original_run = receiver.run
        transport = StreamableHttpTransport(
            "https://mock.example/mcp", httpx_client_factory=client_factory
        )

        async def run(*, on_subscribed: Callable[[], None]) -> None:
            await original_run(transport=transport, on_subscribed=on_subscribed)

        error: TimelineItem | None = None
        async with aclosing(engine.subscribe()) as timeline:
            await anext(timeline)
            async with provider_app.lifespan(provider_app):
                with patch.object(receiver, "run", side_effect=run):
                    async with app.router.lifespan_context(app):
                        async with asyncio.timeout(3):
                            async for item in timeline:
                                if item.kind is TimelineKind.ERROR:
                                    error = item
                                    break
        assert error is not None
        assert captured
        assert captured[0].startswith("whsec_")
        assert secret == captured[0]
        assert secret not in error.content
        assert "rejected secret ***" in error.content
    finally:
        logger.close()
    log_text = (tmp_path / "app.jsonl").read_text(encoding="utf-8")
    assert secret not in log_text
    assert "rejected secret ***" in log_text


def test_lifespan_start_failure_logs_and_serve_delegates_to_uvicorn(
    tmp_path: Path,
) -> None:
    engine, push, _store, llm, logger = _build_engine(tmp_path)
    llm.start_result = Err(AppError(AppErrorKind.LLM, "mcp fail"))

    with (
        pytest.raises(RuntimeError, match="mcp fail"),
        TestClient(create_app(engine, push)),
    ):
        pass
    assert logger.entries[0].event == "server_start_failed"

    llm.start_result = Ok(None)
    calls: list[tuple[object, str, int, str, int]] = []
    with patch(
        "my_agents.shell.server.uvicorn.run",
        side_effect=lambda app, host, port, log_level, timeout_graceful_shutdown: (
            calls.append((app, host, port, log_level, timeout_graceful_shutdown))
        ),
    ):
        serve(engine, push, "127.0.0.1", 8123)
    assert calls[0][1:] == ("127.0.0.1", 8123, "warning", 5)


def test_main_reports_settings_and_engine_failures(tmp_path: Path, capsys) -> None:
    assert main(env={"SERVER_PORT": "bad"}) == 1
    assert "SERVER_PORT" in capsys.readouterr().err

    assert main(env={**_ENV, "DATA_DIR": str(tmp_path), "LLM_API_KEY": ""}) == 1
    assert "LLM_API_KEY is required" in capsys.readouterr().err

    assert (
        main(
            env={
                **_ENV,
                "DATA_DIR": str(tmp_path),
                "LLM_API_KEY": "k",
                "MCP_SERVERS_JSON": "{",
            }
        )
        == 1
    )
    assert "MCP_SERVERS_JSON" in capsys.readouterr().err


def test_main_reports_unreadable_soul_and_invalid_push_configuration(
    tmp_path: Path, capsys
) -> None:
    bad_root = tmp_path / "bad-soul" / "memory"
    bad_root.mkdir(parents=True)
    (bad_root / "SOUL.md").write_bytes(b"\xff")
    assert main(env={**_ENV, "DATA_DIR": str(tmp_path / "bad-soul")}) == 1
    assert "Cannot read memory file SOUL.md" in capsys.readouterr().err

    assert (
        main(
            env={
                **_ENV,
                "DATA_DIR": str(tmp_path),
                "VAPID_SUBJECT": "mailto:ops@example.com",
            },
        )
        == 1
    )
    assert "VAPID_PRIVATE_KEY is required" in capsys.readouterr().err


def test_main_reports_log_path_and_memory_init_failure(tmp_path: Path, capsys) -> None:
    assert main(env={**_ENV, "DATA_DIR": str(tmp_path), "LOG_PATH": str(tmp_path)}) == 1
    assert "Error: cannot open log file:" in capsys.readouterr().err

    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    assert main(env={**_ENV, "DATA_DIR": str(blocker)}) == 1
    assert "Cannot initialize memory directory" in capsys.readouterr().err


def test_main_uses_log_path_and_starts_the_server(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    outputs: list[str] = []
    calls: list[tuple[object, object, str, int, dict[str, object]]] = []

    def fake_serve(
        engine: object, push: object, host: str, port: int, **options: object
    ) -> None:
        calls.append((engine, push, host, port, options))

    with patch("my_agents.shell.server.serve", side_effect=fake_serve):
        assert (
            main(
                env={
                    **_ENV,
                    "DATA_DIR": str(tmp_path),
                    "SERVER_HOST": "0.0.0.0",
                    "SERVER_PORT": "9001",
                    "WEB_DIST_DIR": str(tmp_path / "dist"),
                    "LOG_PATH": str(log_path),
                },
                write_output=outputs.append,
            )
            == 0
        )

    assert outputs == ["my-agents listening on http://0.0.0.0:9001"]
    assert calls[0][2:4] == ("0.0.0.0", 9001)
    assert calls[0][4] == {"web_dist_dir": tmp_path / "dist", "mcp_receivers": {}}
    assert log_path.read_text(encoding="utf-8") == ""


def test_main_uses_stderr_logger_and_default_web_dist(tmp_path: Path, capsys) -> None:
    outputs: list[str] = []

    def fake_serve(
        engine: object, push: object, host: str, port: int, **options: object
    ) -> None:
        del push, host, port, options
        assert isinstance(engine, CharacterEngine)
        engine.logger.log(LogEntry(LogLevel.INFO, "ignored", "sk-test-key"))
        engine.logger.log(LogEntry(LogLevel.ERROR, "boom", "failed sk-test-key"))

    with (
        patch("my_agents.shell.server.serve", side_effect=fake_serve),
        patch.object(Path, "is_file", return_value=True),
    ):
        assert (
            main(
                env={
                    **_ENV,
                    "DATA_DIR": str(tmp_path),
                    "SERVER_HOST": "127.0.0.1",
                    "SERVER_PORT": "8123",
                },
                write_output=outputs.append,
            )
            == 0
        )
    assert outputs == ["my-agents listening on http://127.0.0.1:8123"]
    assert capsys.readouterr().err == "Error: [boom] failed ***\n"


def test_main_uses_process_environment_when_env_is_omitted(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    process_env = {
        **_ENV,
        "DATA_DIR": str(tmp_path),
        "SERVER_HOST": "127.0.0.1",
        "SERVER_PORT": "8124",
    }
    outputs: list[str] = []
    with (
        patch("my_agents.shell.server.environ", process_env),
        patch("my_agents.shell.server.serve"),
    ):
        assert main(write_output=outputs.append) == 0

    assert outputs == ["my-agents listening on http://127.0.0.1:8124"]


def test_web_dist_serving_static_assets_and_guards(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "nested").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app shell</html>", encoding="utf-8")
    (dist / "sw.js").write_text(
        "self.addEventListener('push', () => {});", encoding="utf-8"
    )
    (dist / "manifest.webmanifest").write_text('{"name":"my-agents"}', encoding="utf-8")
    (dist / "nested" / "app.css").write_text("body{}", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("do not serve", encoding="utf-8")
    (dist / "leak.txt").symlink_to(secret)

    engine, push, _store, _llm, _logger = _build_engine(tmp_path / "data")
    with TestClient(create_app(engine, push, web_dist_dir=dist)) as client:
        index = client.get("/")
        assert index.status_code == HTTPStatus.OK
        assert index.text == "<html>app shell</html>"
        assert index.headers["cache-control"] == "no-cache"

        service_worker = client.get("/sw.js")
        assert service_worker.status_code == HTTPStatus.OK
        assert service_worker.headers["cache-control"] == "no-cache"
        assert service_worker.headers["service-worker-allowed"] == "/"

        manifest = client.get("/manifest.webmanifest")
        assert manifest.status_code == HTTPStatus.OK
        assert manifest.headers["content-type"].startswith("application/manifest+json")
        assert manifest.headers["cache-control"] == "no-cache"

        asset = client.get("/nested/app.css")
        assert asset.status_code == HTTPStatus.OK
        assert asset.text == "body{}"

        for path in (
            "/missing.js",
            "/nested",
            "/leak.txt",
            "/%2e%2e/secret.txt",
            "/nested/%2e%2e/%2e%2e/secret.txt",
        ):
            missing = client.get(path)
            assert missing.status_code == HTTPStatus.NOT_FOUND
            assert missing.json() == {"error": "not_found"}

    empty = tmp_path / "empty-dist"
    empty.mkdir()
    (empty / "asset.js").write_text("x", encoding="utf-8")
    with TestClient(create_app(engine, push, web_dist_dir=empty)) as client:
        missing_index = client.get("/")
        assert missing_index.status_code == HTTPStatus.NOT_FOUND
        assert missing_index.json()["error"] == "web_ui_not_built"


def test_push_endpoints_validate_register_and_delete(tmp_path: Path) -> None:
    engine, push, store, _llm, _logger = _build_engine(tmp_path / "push")
    valid_keys = _valid_keys()
    valid_p256dh = valid_keys["p256dh"]
    valid_auth = valid_keys["auth"]
    with TestClient(create_app(engine, push)) as client:
        vapid = client.get("/push/vapid-public-key")
        assert vapid.json() == {"public_key": None}

        bad_json = client.post("/push/subscriptions", content=b"{")
        assert bad_json.status_code == HTTPStatus.BAD_REQUEST
        assert bad_json.json() == {"error": "invalid_json"}

        invalid_bodies = [
            {},
            {"endpoint": 123, "keys": valid_keys},
            {"endpoint": "", "keys": valid_keys},
            {"endpoint": "http://remote.example/push", "keys": valid_keys},
            {"endpoint": "ftp://example.com/push", "keys": valid_keys},
            {"endpoint": "https://", "keys": valid_keys},
            {"endpoint": "https://push.example.com/1"},
            {"endpoint": "https://push.example.com/1", "keys": []},
            {"endpoint": "https://push.example.com/1", "keys": {"auth": valid_auth}},
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": "", "auth": valid_auth},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": "!!!", "auth": valid_auth},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": "a", "auth": valid_auth},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {
                    "p256dh": _b64url(b"\x04" + b"\x00" * 64),
                    "auth": valid_auth,
                },
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": _b64url(b"\x01" * 64), "auth": valid_auth},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": valid_p256dh, "auth": ""},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": valid_p256dh, "auth": "!!!"},
            },
            {
                "endpoint": "https://push.example.com/1",
                "keys": {"p256dh": valid_p256dh, "auth": "YXV0aA"},
            },
            {"endpoint": "https://push.example.com/a b", "keys": valid_keys},
            {"endpoint": "https://push.example.com/a\x01", "keys": valid_keys},
            {
                "endpoint": "https://user:pass@push.example.com/1",
                "keys": valid_keys,
            },
            {"endpoint": "https://push.example.com/1#frag", "keys": valid_keys},
            {"endpoint": "https://push.example.com:bad/1", "keys": valid_keys},
        ]
        for body in invalid_bodies:
            response = client.post("/push/subscriptions", json=body)
            assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, body
            assert response.json() == {"error": "invalid_subscription"}

        for endpoint in (
            "https://push.example.com/1",
            "http://127.0.0.1:8080/push",
            "http://localhost/push",
            "http://[::1]:9000/push",
            "https://push.example.com/2",
            "https://push.example.com/3",
        ):
            response = client.post(
                "/push/subscriptions",
                json={
                    "endpoint": endpoint,
                    "keys": valid_keys,
                },
            )
            assert response.status_code == HTTPStatus.CREATED, endpoint
            assert response.json() == {"status": "subscribed", "endpoint": endpoint}

        saved = store.list_push_subscriptions()
        assert isinstance(saved, Ok)
        assert len(saved.value) == 6
        assert saved.value[0].auth.get_secret_value() == valid_auth

        by_body = client.request(
            "DELETE",
            "/push/subscriptions",
            content=json.dumps({"endpoint": "https://push.example.com/2"}).encode(),
        )
        assert by_body.status_code == HTTPStatus.OK
        assert by_body.json() == {"deleted": True}
        missing = client.request(
            "DELETE",
            "/push/subscriptions",
            content=json.dumps(
                {"endpoint": "https://push.example.com/absent"}
            ).encode(),
        )
        assert missing.json() == {"deleted": False}

        empty = client.request("DELETE", "/push/subscriptions", content=b"")
        assert empty.status_code == HTTPStatus.BAD_REQUEST
        assert empty.json() == {"error": "invalid_json"}

        bad_json = client.request("DELETE", "/push/subscriptions", content=b"{")
        assert bad_json.status_code == HTTPStatus.BAD_REQUEST
        assert bad_json.json() == {"error": "invalid_json"}

        bad_shape = client.request("DELETE", "/push/subscriptions", content=b"[]")
        assert bad_shape.status_code == HTTPStatus.BAD_REQUEST
        assert bad_shape.json() == {"error": "body_must_be_object"}

        bad_endpoint = client.request(
            "DELETE",
            "/push/subscriptions",
            content=json.dumps({"endpoint": 123}).encode(),
        )
        assert bad_endpoint.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
        assert bad_endpoint.json() == {"error": "invalid_endpoint"}

        query_only = client.delete(
            "/push/subscriptions",
            params={"endpoint": "https://push.example.com/3"},
        )
        assert query_only.status_code == HTTPStatus.BAD_REQUEST
        assert query_only.json() == {"error": "invalid_json"}

        store.failures["upsert_push_subscription"] = AppError(
            AppErrorKind.STORAGE, "save failed"
        )
        failed_save = client.post(
            "/push/subscriptions",
            json={"endpoint": "https://push.example.com/9", "keys": valid_keys},
        )
        assert failed_save.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert failed_save.json()["message"] == "save failed"
        store.failures.clear()

        store.failures["delete_push_subscription"] = AppError(
            AppErrorKind.STORAGE, "delete failed"
        )
        failed_delete = client.request(
            "DELETE",
            "/push/subscriptions",
            content=json.dumps({"endpoint": "https://push.example.com/3"}).encode(),
        )
        assert failed_delete.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        store.failures.clear()


def test_push_vapid_key_enabled_with_service(tmp_path: Path) -> None:
    private = _b64url(
        ec.generate_private_key(ec.SECP256R1())
        .private_numbers()
        .private_value.to_bytes(32, "big")
    )
    http_client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _request: httpx2.Response(201))
    )
    engine, push, _store, _llm, _logger = _build_engine(
        tmp_path / "vapid",
        http_client=http_client,
        VAPID_PRIVATE_KEY=private,
        VAPID_SUBJECT="mailto:ops@example.com",
    )
    assert push.public_key is not None
    with TestClient(create_app(engine, push)) as client:
        response = client.get("/push/vapid-public-key")
        assert response.json() == {"public_key": push.public_key}
    assert http_client.is_closed is True


def test_stream_rejects_invalid_cursors(tmp_path: Path) -> None:
    engine, push, _store, _llm, _logger = _build_engine(tmp_path / "cursor")
    with TestClient(create_app(engine, push)) as client:
        for raw in (
            "nope",
            "",
            "2026-05-01T12:00:00",
            "2026-05-01T12:00:00|msg:1",
            "00000000-0000-4000-8000-000000000000",
        ):
            response = client.get(f"/stream?since={quote(raw, safe='')}")
            assert response.status_code == HTTPStatus.BAD_REQUEST
            assert response.json() == {"error": "invalid_since"}


def _data_items(lines: Iterable[str], count: int) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for line in lines:
        if line.startswith("data: "):
            item = json.loads(line.removeprefix("data: "))
            if item["kind"] == "status":
                continue
            items.append(item)
            if len(items) >= count:
                return items
    raise AssertionError("stream ended before expected items")


def test_stream_replays_cursor_and_continues_live(tmp_path: Path) -> None:
    engine, push, _store, _llm, _logger = _build_engine(tmp_path / "replay")
    with TestClient(create_app(engine, push)) as client:
        with client.stream("GET", "/stream") as response:
            lines = response.iter_lines()
            assert next(lines) == "retry: 3000"
            for message in (
                "server test user message one",
                "server test user message two",
            ):
                accepted = client.post("/chat", json={"message": message})
                assert accepted.status_code == HTTPStatus.ACCEPTED
            timeline = _data_items(lines, 4)
        cursor = str(timeline[1]["item_id"])
        with client.stream(
            "GET",
            f"/stream?since={quote(cursor, safe='')}",
            headers={"Last-Event-ID": "invalid"},
        ) as response:
            assert response.status_code == HTTPStatus.OK
            chat_response = client.post(
                "/chat", json={"message": "server test user message three"}
            )
            assert chat_response.status_code == HTTPStatus.ACCEPTED
            replayed = _data_items(response.iter_lines(), 4)
        assert replayed[:2] == timeline[2:]
        assert replayed[2]["item_id"] == chat_response.json()["message_id"]
        assert (replayed[2]["content"], replayed[2]["origin"]) == (
            "server test user message three",
            "user",
        )
        assert (replayed[3]["content"], replayed[3]["origin"]) == (
            "server reply",
            "reply",
        )

        with client.stream(
            "GET",
            "/stream",
            headers={"Last-Event-ID": str(timeline[3]["item_id"])},
        ) as response:
            assert response.status_code == HTTPStatus.OK
            assert _data_items(response.iter_lines(), 1)[0] == replayed[2]


def test_stream_replays_more_than_one_page(tmp_path: Path) -> None:
    engine, push, _store, _llm, _logger = _build_engine(tmp_path)
    with TestClient(create_app(engine, push)) as client:
        receipts = [
            client.post("/chat", json={"message": f"recorded message {index}"})
            for index in range(201)
        ]
        assert all(receipt.status_code == HTTPStatus.ACCEPTED for receipt in receipts)
        with client.stream(
            "GET", "/stream?since=00000000-0000-7000-8000-000000000000"
        ) as response:
            results = _data_items(response.iter_lines(), 201)
        assert [item["item_id"] for item in results] == [
            receipt.json()["message_id"] for receipt in receipts
        ]


class _ScriptedEngine(CharacterEngine):
    def __init__(
        self,
        replay: Result[tuple[TimelineItem, ...], AppError],
        live: tuple[TimelineItem, ...],
        wait: asyncio.Event | None = None,
    ) -> None:
        self._replay = replay
        self._live = live
        self._wait = wait

    async def subscribe(self) -> AsyncGenerator[TimelineItem]:
        if self._wait is not None:
            await self._wait.wait()
        for item in self._live:
            yield item

    def get_timeline(
        self,
        *,
        limit: int = DEFAULT_TIMELINE_LIMIT,
        after_id: str | None = None,
        before_id: str | None = None,
    ) -> Result[tuple[TimelineItem, ...], AppError]:
        del limit, after_id, before_id
        return self._replay


@pytest.mark.anyio
async def test_stream_helper_deduplicates_replay_and_handles_errors() -> None:
    server_module = importlib.import_module("my_agents.shell.server")
    stream_fn = getattr(server_module, _STREAM_NAME)
    now = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    first = TimelineItem(
        TimelineKind.TURN,
        "default",
        "first",
        now,
        item_id="01960000-0000-7000-8000-000000000001",
    )
    second = TimelineItem(
        TimelineKind.TURN,
        "default",
        "second",
        now,
        item_id="01960000-0000-7000-8000-000000000002",
    )
    duplicate_engine = _ScriptedEngine(Ok((first,)), (first, second))
    frames = [frame async for frame in stream_fn(duplicate_engine, first.item_id)]
    assert frames[0] == "retry: 3000\n\n"
    assert len(frames) == 3
    assert f"id: {first.item_id}" in frames[1]
    assert f"id: {second.item_id}" in frames[2]

    error_engine = _ScriptedEngine(
        Err(AppError(AppErrorKind.STORAGE, "replay failed")), (second,)
    )
    error_frames = [frame async for frame in stream_fn(error_engine, first.item_id)]
    assert len(error_frames) == 2
    assert error_frames[0] == "retry: 3000\n\n"
    assert error_frames[1].startswith("data: ")
    error = json.loads(error_frames[1].removeprefix("data: "))
    assert (error["kind"], error["content"]) == ("error", "replay failed")

    stopped_frames = [
        frame
        async for frame in stream_fn(_ScriptedEngine(Ok((first,)), ()), first.item_id)
    ]
    assert len(stopped_frames) == 2
    assert stopped_frames[0] == "retry: 3000\n\n"
    assert stopped_frames[1].startswith(f"id: {first.item_id}\n")

    cancellable = stream_fn(
        _ScriptedEngine(Ok((first,)), (), asyncio.Event()),
        first.item_id,
    )
    assert await anext(cancellable) == "retry: 3000\n\n"
    assert (await anext(cancellable)).startswith("id: ")
    await cancellable.aclose()


@pytest.mark.anyio
async def test_stream_cursor_tracks_durable_items_and_skips_duplicates() -> None:
    server_module = importlib.import_module("my_agents.shell.server")
    stream_fn = getattr(server_module, _STREAM_NAME)
    now = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    first = TimelineItem(
        TimelineKind.TURN,
        "default",
        "first",
        now,
        item_id="01960000-0000-7000-8000-000000000001",
    )
    second = TimelineItem(
        TimelineKind.TURN,
        "default",
        "second",
        now,
        item_id="01960000-0000-7000-8000-000000000002",
    )
    third = TimelineItem(
        TimelineKind.TURN,
        "default",
        "third",
        now,
        item_id="01960000-0000-7000-8000-000000000003",
    )
    status = TimelineItem(
        TimelineKind.STATUS,
        "default",
        "working",
        now,
        item_id="01960000-0000-7000-8000-000000000004",
    )
    transient_error = TimelineItem(
        TimelineKind.ERROR, "default", "write failed", now, item_id=""
    )
    engine = _ScriptedEngine(
        Ok(()), (status, transient_error, third, first, second, third)
    )
    frames = [frame async for frame in stream_fn(engine, first.item_id)]
    assert frames[0] == "retry: 3000\n\n"
    assert len(frames) == 5
    assert frames[1].startswith("data: ")
    data = json.loads(frames[1].removeprefix("data: "))
    assert (data["kind"], data["content"]) == ("status", "working")
    assert frames[2].startswith("data: ")
    error = json.loads(frames[2].removeprefix("data: "))
    assert error["item_id"]
    assert (error["kind"], error["content"]) == ("error", "write failed")
    assert frames[3].startswith(f"id: {third.item_id}\n")
    assert frames[4].startswith("data: ")
    assert f"id: {second.item_id}" not in frames[4]

    no_cursor = [frame async for frame in stream_fn(engine, None)]
    assert no_cursor[0] == "retry: 3000\n\n"
    assert len(no_cursor) == 7
    assert no_cursor[1] == frames[1]
    assert no_cursor[2].startswith("data: ")
    assert all(frame.startswith("id: ") for frame in no_cursor[3:])


@pytest.mark.anyio
async def test_stream_emits_retry_and_keepalive_without_dropping_subscription() -> None:
    server_module = importlib.import_module("my_agents.shell.server")
    stream_fn = getattr(server_module, _STREAM_NAME)
    now = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    item = TimelineItem(
        TimelineKind.TURN,
        "default",
        "live after keepalive",
        now,
        item_id="01960000-0000-7000-8000-000000000010",
    )
    gate = asyncio.Event()
    gen = stream_fn(
        _ScriptedEngine(Ok(()), (item,), wait=gate),
        None,
        keepalive_seconds=0.02,
        retry_ms=2500,
    )
    assert await anext(gen) == "retry: 2500\n\n"
    assert await asyncio.wait_for(anext(gen), timeout=1.0) == ": keepalive\n\n"
    gate.set()
    live = await asyncio.wait_for(anext(gen), timeout=1.0)
    assert live.startswith(f"id: {item.item_id}\n")
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(gen), timeout=1.0)

    idle_gen = stream_fn(
        _ScriptedEngine(Ok(()), (), wait=asyncio.Event()),
        None,
        keepalive_seconds=0.02,
    )
    assert await anext(idle_gen) == "retry: 3000\n\n"
    assert await asyncio.wait_for(anext(idle_gen), timeout=1.0) == ": keepalive\n\n"
    await idle_gen.aclose()
