import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server import FastMCP
from fastmcp.server.extensions import MethodBinding, ServerExtension
from flow_res import Err, Ok, Result
from mcp.types import PaginatedRequestParams, RequestParams
from pydantic import HttpUrl, JsonValue, SecretStr
from standardwebhooks.webhooks import Webhook
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp

from my_agents.core.types import AppError, AppErrorKind, EventReceipt, EventStatus
from my_agents.shell.mcp import HttpMcpServer, McpEventSubscription
from my_agents.shell.mcp_events import EVENTS_EXTENSION, McpEventReceiver
from my_agents.shell.store import Store


class Delivery(RequestParams):
    mode: str
    url: HttpUrl
    secret: SecretStr


class Subscribe(RequestParams):
    name: str
    arguments: dict[str, JsonValue]
    delivery: Delivery
    cursor: str | None = None


async def deliver(
    callback: httpx2.AsyncClient,
    delivery: Delivery,
    message_id: str,
    payload: Mapping[str, JsonValue],
    *,
    tamper: bool = False,
    subscription_id: str = "sub_location",
) -> httpx2.Response:
    body = json.dumps(dict(payload)).encode()
    now = datetime.now(UTC)
    return await callback.post(
        str(delivery.url),
        content=body + b" " if tamper else body,
        headers={
            "x-mcp-subscription-id": subscription_id,
            "webhook-id": message_id,
            "webhook-timestamp": str(int(now.timestamp())),
            "webhook-signature": Webhook(delivery.secret.get_secret_value()).sign(
                message_id, now, body
            ),
        },
    )


class MockLocationEvents(ServerExtension):
    identifier = EVENTS_EXTENSION

    def __init__(self, callback: httpx2.AsyncClient) -> None:
        self.callback = callback
        self.subscribed: asyncio.Queue[Subscribe] = asyncio.Queue()
        self.listed: list[str | None] = []
        self.available = True
        self.expiring = True
        self.refresh_gate: asyncio.Event | None = None
        self.expired_refreshes = 0
        self.gap_after_refresh = False

    def methods(self) -> tuple[MethodBinding, ...]:
        return (
            MethodBinding("events/list", PaginatedRequestParams, self.list_events),
            MethodBinding("events/subscribe", Subscribe, self.subscribe),
        )

    async def list_events(
        self, _context: object, params: PaginatedRequestParams
    ) -> dict[str, JsonValue]:
        self.listed.append(params.cursor)
        if not self.available:
            return {"resultType": "complete", "events": []}
        if params.cursor is None:
            return {"resultType": "complete", "events": [], "nextCursor": "page-2"}
        return {
            "resultType": "complete",
            "events": [
                {
                    "name": "location.recorded",
                    "delivery": ["webhook"],
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tid": {"type": "string"}},
                    },
                    "payloadSchema": {"type": "object"},
                }
            ],
        }

    async def subscribe(
        self, _context: object, params: Subscribe
    ) -> dict[str, JsonValue]:
        assert params.name == "location.recorded"
        assert params.arguments == {"tid": "IP"}
        assert params.delivery.mode == "webhook"
        assert str(params.delivery.url) == "https://agent.example/hooks/location"
        response = await deliver(
            self.callback,
            params.delivery,
            "msg_verification_example",
            {"type": "verification", "challenge": "sample-nonce"},
        )
        assert response.json() == {"challenge": "sample-nonce"}
        first = self.expiring
        self.expiring = False
        self.subscribed.put_nowait(params)
        if not first and self.refresh_gate is not None:
            await self.refresh_gate.wait()
        expires = first or self.expired_refreshes > 0
        if not first and expires:
            self.expired_refreshes -= 1
        gap = self.gap_after_refresh and not expires
        refresh_before = datetime.now(UTC) + timedelta(seconds=0.5 if first else -1)
        return {
            "resultType": "complete",
            "id": "sub_location",
            "refreshBefore": refresh_before.isoformat() if expires else None,
            "cursor": "begin" if first else ("after-quiet-gap" if gap else "refreshed"),
            "truncated": first or gap,
        }


def movement_history() -> dict[str, JsonValue]:
    return {
        "observations": [
            {"tid": "IP", "latitude": 35.1},
            {"tid": "IP", "latitude": 35.2},
        ]
    }


def mock_transport(app: ASGIApp) -> StreamableHttpTransport:
    def client_factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **_kwargs: object,
    ) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            headers=headers,
            timeout=timeout,
            auth=auth,
        )

    return StreamableHttpTransport(
        "https://mock.example/mcp",
        httpx_client_factory=client_factory,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("terminate_during_refresh", [False, True])
async def test_signed_events_and_unnotified_mcp_history(
    terminate_during_refresh: bool,
    tmp_path: Path,
) -> None:
    observed: list[tuple[str, str, str, datetime, Mapping[str, JsonValue]]] = []
    errors: list[tuple[str, AppError]] = []
    accepted_grants = 0
    fail_ingest = False
    refresh_applied = asyncio.Event()

    def on_subscribed() -> None:
        nonlocal accepted_grants
        accepted_grants += 1

    async def report_error(event: str, error: AppError) -> None:
        errors.append((event, error))
        if event == "mcp_event_gap" and len(errors) == 3:
            refresh_applied.set()

    async def ingest(
        source: str,
        event_id: str,
        name: str,
        timestamp: datetime,
        data: Mapping[str, JsonValue],
    ) -> Result[EventReceipt, AppError]:
        if fail_ingest:
            return Err(AppError(AppErrorKind.STORAGE, "cannot save"))
        observed.append((source, event_id, name, timestamp, data))
        return Ok(EventReceipt(event_id, False, EventStatus.RECEIVED))

    subscription = McpEventSubscription(
        name="location.recorded",
        arguments={"tid": "IP"},
        callback_url=HttpUrl("https://agent.example/hooks/location"),
    )
    source = HttpMcpServer("location", SecretStr("https://mock.example/mcp"))
    db_path = tmp_path / "character.sqlite"
    receiver = McpEventReceiver(
        source,
        subscription,
        ingest,
        report_error,
        store=Store(db_path),
    )

    async def receive(request: HttpRequest) -> Response:
        return await receiver.receive(request, await request.body())

    callback_app = Starlette(
        routes=[Route("/hooks/location", receive, methods=["POST"])]
    )
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=callback_app)
    ) as callback:
        extension = MockLocationEvents(callback)
        refresh_gate = asyncio.Event()
        extension.refresh_gate = refresh_gate
        extension.expired_refreshes = 0 if terminate_during_refresh else 2
        extension.gap_after_refresh = not terminate_during_refresh
        server = FastMCP("mock-location")
        server.add_extension(extension)
        server.tool(movement_history)
        app = server.http_app(stateless_http=True, json_response=True)

        async with app.lifespan(app):
            transport = mock_transport(app)
            task = asyncio.create_task(
                receiver.run(
                    transport=transport,
                    on_subscribed=None if terminate_during_refresh else on_subscribed,
                )
            )
            try:
                subscription_request = await asyncio.wait_for(
                    extension.subscribed.get(), timeout=3
                )
                delivery = subscription_request.delivery
                assert extension.listed == [None, "page-2"]
                assert subscription_request.cursor is None
                refreshed = await asyncio.wait_for(
                    extension.subscribed.get(), timeout=3
                )
                assert refreshed.cursor == "begin"
                assert accepted_grants == (0 if terminate_during_refresh else 1)
                payload: dict[str, JsonValue] = {
                    "eventId": "upstream-2",
                    "name": "location.recorded",
                    "timestamp": "2026-11-30T01:00:00Z",
                    "data": {"tid": "IP", "latitude": 35.2},
                }
                unknown = await deliver(
                    callback,
                    delivery,
                    "msg_unknown_subscription",
                    payload,
                    subscription_id="sub_unknown",
                )
                assert unknown.status_code == 503
                assert unknown.content == b""
                malformed = await deliver(
                    callback, delivery, "msg_invalid_shape", {"eventId": 3}
                )
                assert malformed.status_code == 400
                assert malformed.content == b""
                wrong_name = await deliver(
                    callback,
                    delivery,
                    "msg_unexpected_event",
                    {**payload, "name": "location.other"},
                )
                assert wrong_name.status_code == 400
                assert wrong_name.content == b""
                fail_ingest = True
                unavailable = await deliver(
                    callback, delivery, "msg_location_example", payload
                )
                assert unavailable.status_code == 503
                assert unavailable.content == b""
                fail_ingest = False
                invalid = await deliver(
                    callback, delivery, "msg_location_example", payload, tamper=True
                )
                assert invalid.status_code == 401
                assert invalid.content == b""
                async with asyncio.timeout(3):
                    while True:
                        valid = await deliver(
                            callback, delivery, "msg_location_example", payload
                        )
                        if valid.status_code != 503:
                            break
                        await asyncio.sleep(0.01)
                assert valid.status_code == 204
                duplicate = await deliver(
                    callback, delivery, "msg_location_example", payload
                )
                assert duplicate.status_code == 410
                assert duplicate.content == b""
                async with Client(mock_transport(app)) as client:
                    result = await client.call_tool("movement_history", {})
                assert result.structured_content == movement_history()
                assert observed == [
                    (
                        "location",
                        "upstream-2",
                        "location.recorded",
                        datetime(2026, 11, 30, 1, tzinfo=UTC),
                        {"tid": "IP", "latitude": 35.2},
                    )
                ]
                gap = await deliver(
                    callback,
                    delivery,
                    "msg_gap_example",
                    {"type": "gap", "cursor": "after-gap"},
                )
                assert gap.status_code == 204
                if not terminate_during_refresh:
                    after_gap = await deliver(
                        callback,
                        delivery,
                        "msg_location_after_gap",
                        {
                            **payload,
                            "eventId": "upstream-3",
                            "cursor": "after-occurrence",
                        },
                    )
                    assert after_gap.status_code == 204
                    refresh_gate.set()
                    next_refresh = await asyncio.wait_for(
                        extension.subscribed.get(), timeout=3
                    )
                    assert next_refresh.cursor == "after-occurrence"
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(extension.subscribed.get(), timeout=1.25)
                    assert accepted_grants == 1
                    recovered = await asyncio.wait_for(
                        extension.subscribed.get(), timeout=3
                    )
                    assert recovered.cursor == "refreshed"
                    await asyncio.wait_for(refresh_applied.wait(), timeout=3)
                    assert accepted_grants == 2
                termination: dict[str, JsonValue] = {
                    "type": "terminated",
                    "error": {
                        "code": -32024,
                        "message": f"Access revoked for {delivery.secret.get_secret_value()}",
                    },
                }
                ended = await deliver(
                    callback, delivery, "msg_terminated_example", termination
                )
                assert ended.status_code == 204
                repeated_end = await deliver(
                    callback, delivery, "msg_terminated_example", termination
                )
                assert repeated_end.status_code == 410
                assert repeated_end.content == b""
                refresh_gate.set()
                await asyncio.wait_for(task, timeout=3)
                await asyncio.wait_for(receiver.run(transport=mock_transport(app)), 3)
                assert extension.subscribed.empty()
                assert [
                    (event, error.kind, error.message) for event, error in errors
                ] == [
                    (
                        "mcp_event_gap",
                        AppErrorKind.LLM,
                        "MCP Events subscription for location: the provider cannot replay all events.",
                    ),
                    *(
                        [
                            (
                                "mcp_event_gap",
                                AppErrorKind.LLM,
                                "MCP Events subscription for location: the provider cannot replay all events.",
                            )
                        ]
                        if not terminate_during_refresh
                        else []
                    ),
                    (
                        "mcp_event_gap",
                        AppErrorKind.LLM,
                        "MCP Events subscription for location: the provider cannot replay all events.",
                    ),
                    (
                        "mcp_subscription_terminated",
                        AppErrorKind.LLM,
                        "MCP Events subscription for location: Access revoked for ***",
                    ),
                ]
                assert delivery.secret.get_secret_value() not in errors[-1][1].message
                receiver = McpEventReceiver(
                    source, subscription, ingest, report_error, store=Store(db_path)
                )
                task = asyncio.create_task(receiver.run(transport=mock_transport(app)))
                resumed = await asyncio.wait_for(extension.subscribed.get(), timeout=3)
                assert resumed.cursor == (
                    "after-gap" if terminate_during_refresh else "after-quiet-gap"
                )
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("advertised", "message"),
    [
        (False, "does not advertise Events"),
        (True, "does not offer webhook delivery"),
    ],
)
async def test_subscription_requires_advertised_webhooks(
    advertised: bool, message: str, tmp_path: Path
) -> None:
    async def ingest(
        _source: str,
        _event_id: str,
        _name: str,
        _timestamp: datetime,
        _data: Mapping[str, JsonValue],
    ) -> Result[EventReceipt, AppError]:
        raise AssertionError("No events may be ingested")

    async def report_error(_event: str, _error: AppError) -> None:
        raise AssertionError("No subscription was accepted")

    subscription = McpEventSubscription(
        name="location.recorded",
        callback_url=HttpUrl("https://agent.example/hooks/location"),
    )
    receiver = McpEventReceiver(
        HttpMcpServer("location", SecretStr("https://mock.example/mcp")),
        subscription,
        ingest,
        report_error,
        store=Store(tmp_path / "character.sqlite"),
    )
    async with httpx2.AsyncClient() as callback:
        provider = FastMCP("mock-location")
        if advertised:
            extension = MockLocationEvents(callback)
            extension.available = False
            provider.add_extension(extension)
        app = provider.http_app(stateless_http=True, json_response=True)
        async with app.lifespan(app):
            with pytest.raises(RuntimeError, match=message):
                await receiver.run(transport=mock_transport(app))


@pytest.mark.anyio
async def test_subscription_and_webhook_report_cursor_storage_failure(
    tmp_path: Path,
) -> None:
    database = Store(tmp_path / "character.sqlite")
    storage_error = AppError(AppErrorKind.STORAGE, "cannot save cursor")
    observed: list[str] = []

    async def ingest(
        _source: str,
        event_id: str,
        _name: str,
        _timestamp: datetime,
        _data: Mapping[str, JsonValue],
    ) -> Result[EventReceipt, AppError]:
        observed.append(event_id)
        return Ok(EventReceipt(event_id, False, EventStatus.RECEIVED))

    async def report_error(_event: str, _error: AppError) -> None:
        raise AssertionError("The provider must retry the unacknowledged delivery")

    receiver = McpEventReceiver(
        HttpMcpServer("location", SecretStr("https://mock.example/mcp")),
        McpEventSubscription(
            name="location.recorded",
            arguments={"tid": "IP"},
            callback_url=HttpUrl("https://agent.example/hooks/location"),
        ),
        ingest,
        report_error,
        store=database,
    )

    with (
        patch.object(database, "mcp_event_cursor", return_value=Err(storage_error)),
        pytest.raises(RuntimeError, match="cannot save cursor"),
    ):
        await receiver.run()

    async def receive(request: HttpRequest) -> Response:
        return await receiver.receive(request, await request.body())

    callback_app = Starlette(
        routes=[Route("/hooks/location", receive, methods=["POST"])]
    )
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=callback_app)
    ) as callback:
        extension = MockLocationEvents(callback)
        server = FastMCP("mock-location")
        server.add_extension(extension)
        app = server.http_app(stateless_http=True, json_response=True)
        async with app.lifespan(app):
            with patch.object(
                database, "save_mcp_event_cursor", return_value=Err(storage_error)
            ):
                with pytest.raises(RuntimeError, match="cannot save cursor"):
                    await receiver.run(transport=mock_transport(app))
                subscribe = extension.subscribed.get_nowait()
                gap = await deliver(
                    callback,
                    subscribe.delivery,
                    "msg_gap_example",
                    {"type": "gap", "cursor": "after-gap"},
                )
                assert gap.status_code == 503
                assert gap.content == b""
                occurrence = await deliver(
                    callback,
                    subscribe.delivery,
                    "msg_location_example",
                    {
                        "eventId": "upstream-1",
                        "name": "location.recorded",
                        "timestamp": "2026-11-30T01:00:00Z",
                        "data": {"tid": "IP"},
                        "cursor": "after-occurrence",
                    },
                )
                assert occurrence.status_code == 503
                assert occurrence.content == b""
                assert observed == ["upstream-1"]
