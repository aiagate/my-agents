import asyncio
import base64
import json
import secrets
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from flow_res import Result, is_err
from mcp.client.extension import advertise
from mcp.types import PaginatedRequest, PaginatedRequestParams, Request
from mcp.types import Result as McpResult
from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)
from standardwebhooks.webhooks import Webhook, WebhookVerificationError
from starlette.requests import Request as HttpRequest
from starlette.responses import JSONResponse, Response

from my_agents.core.types import (
    AppError,
    AppErrorKind,
    EventReceipt,
    SecretStr,
    redact_secrets,
)
from my_agents.shell.mcp import HttpMcpServer, McpEventSubscription
from my_agents.shell.store import Store

EVENTS_EXTENSION = "io.modelcontextprotocol/events"
_NO_EXPIRY_REFRESH_SECONDS = 3600.0

type ObservationSink = Callable[
    [str, str, str, datetime, Mapping[str, JsonValue]],
    Awaitable[Result[EventReceipt, AppError]],
]


class _EventDescriptor(BaseModel):
    name: str
    delivery: list[str]
    input_schema: dict[str, JsonValue] = Field(alias="inputSchema")
    payload_schema: dict[str, JsonValue] = Field(alias="payloadSchema")


class _EventList(McpResult):
    events: list[_EventDescriptor]
    next_cursor: str | None = Field(None, alias="nextCursor")


class _SubscribeRequest(Request[dict[str, JsonValue], Literal["events/subscribe"]]):
    method: Literal["events/subscribe"] = "events/subscribe"
    name_param = "name"


class _Subscription(McpResult):
    id: str
    refresh_before: AwareDatetime | None = Field(alias="refreshBefore")
    cursor: str | None = None
    truncated: bool = False


class _Occurrence(BaseModel):
    type: None = None
    event_id: str = Field(alias="eventId")
    name: str
    timestamp: AwareDatetime
    data: dict[str, JsonValue]
    cursor: str | None = None


class _Verification(BaseModel):
    type: Literal["verification"]
    challenge: str


class _Gap(BaseModel):
    type: Literal["gap"]
    cursor: str


class _TerminationError(BaseModel):
    code: int
    message: str


class _Terminated(BaseModel):
    type: Literal["terminated"]
    error: _TerminationError


_DELIVERY = TypeAdapter(_Occurrence | _Verification | _Gap | _Terminated)


class McpEventReceiver:
    def __init__(
        self,
        server: HttpMcpServer,
        subscription: McpEventSubscription,
        ingest: ObservationSink,
        report_error: Callable[[str, AppError], Awaitable[None]],
        *,
        store: Store,
    ) -> None:
        self._server = server
        self._subscription = subscription
        self._ingest = ingest
        self._report_error = report_error
        self._store = store
        self._subscription_key = sha256(
            json.dumps(
                [
                    server.name,
                    server.url.get_secret_value(),
                    subscription.model_dump(mode="json"),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._secret = SecretStr(
            "whsec_" + base64.b64encode(secrets.token_bytes(32)).decode()
        )
        self._webhook = Webhook(self._secret.get_secret_value())
        self._id: str | None = None
        self._cursor: str | None = None
        self._cursor_revision = 0
        self._lock = asyncio.Lock()
        self._seen: dict[tuple[str, str], float] = {}
        self._terminated = asyncio.Event()

    def redact(self, message: str) -> str:
        return redact_secrets(message, (self._secret,))

    async def _report(self, event: str, detail: str) -> None:
        await self._report_error(
            event,
            AppError(
                AppErrorKind.LLM,
                self.redact(
                    f"MCP Events subscription for {self._server.name}: {detail}"
                ),
            ),
        )

    async def _set_cursor(self, cursor: str | None) -> Result[None, AppError]:
        result = await asyncio.to_thread(
            self._store.save_mcp_event_cursor, self._subscription_key, cursor
        )
        if not is_err(result):
            self._cursor = cursor
            self._cursor_revision += 1
        return result

    async def run(
        self,
        *,
        transport: StreamableHttpTransport | None = None,
        on_subscribed: Callable[[], None] | None = None,
    ) -> None:
        if self._terminated.is_set():
            return
        async with self._lock:
            saved = await asyncio.to_thread(
                self._store.mcp_event_cursor, self._subscription_key
            )
            if is_err(saved):
                raise RuntimeError(saved.error.message)
            self._cursor = saved.value
        transport = transport or StreamableHttpTransport(
            self._server.url.get_secret_value(),
            headers={
                key: value.get_secret_value() for key, value in self._server.headers
            },
        )
        async with Client(
            transport, timeout=30.0, extensions=[advertise(EVENTS_EXTENSION)]
        ) as client:
            discovery = await client.session.discover()
            if EVENTS_EXTENSION not in (discovery.capabilities.extensions or {}):
                raise RuntimeError("MCP server does not advertise Events.")
            cursor = None
            while True:
                page = await client.session.send_request(
                    PaginatedRequest[Literal["events/list"]](
                        method="events/list",
                        params=PaginatedRequestParams(cursor=cursor),
                    ),
                    _EventList,
                )
                if any(
                    event.name == self._subscription.name
                    and "webhook" in event.delivery
                    for event in page.events
                ):
                    break
                cursor = page.next_cursor
                if cursor is None:
                    raise RuntimeError(
                        "Configured MCP event does not offer webhook delivery."
                    )
            expired_delay = 1.0
            while True:
                cursor_revision = self._cursor_revision
                result = await client.session.send_request(
                    _SubscribeRequest(
                        params={
                            "name": self._subscription.name,
                            "arguments": self._subscription.arguments,
                            "delivery": {
                                "mode": "webhook",
                                "url": str(self._subscription.callback_url),
                                "secret": self._secret.get_secret_value(),
                            },
                            "cursor": self._cursor,
                        },
                    ),
                    _Subscription,
                )
                async with self._lock:
                    if self._terminated.is_set():
                        return
                    self._id = result.id
                    if self._cursor_revision == cursor_revision:
                        saved_cursor = await self._set_cursor(result.cursor)
                        if is_err(saved_cursor):
                            raise RuntimeError(saved_cursor.error.message)
                if result.truncated:
                    await self._report(
                        "mcp_event_gap", "the provider cannot replay all events."
                    )
                remaining = (
                    None
                    if result.refresh_before is None
                    else (result.refresh_before - datetime.now(UTC)).total_seconds()
                )
                if remaining is not None and remaining <= 0:
                    delay = expired_delay
                    expired_delay = min(expired_delay * 2, 60.0)
                else:
                    expired_delay = 1.0
                    if on_subscribed is not None:
                        on_subscribed()
                    # Refreshing a no-expiry grant also reactivates suspended delivery.
                    delay = (
                        _NO_EXPIRY_REFRESH_SECONDS
                        if remaining is None
                        else max(0.1, remaining * 0.5)
                    )
                try:
                    async with asyncio.timeout(delay):
                        await self._terminated.wait()
                except TimeoutError:
                    continue
                return

    async def receive(self, request: HttpRequest, body: bytes) -> Response:
        subscription_id = request.headers.get("x-mcp-subscription-id")
        if not subscription_id:
            return Response(status_code=400)
        try:
            self._webhook.verify(body, dict(request.headers), json_parse=False)
        except WebhookVerificationError:
            return Response(status_code=401)
        try:
            delivery = _DELIVERY.validate_json(body)
        except ValidationError:
            return Response(status_code=400)
        if isinstance(delivery, _Verification):
            return JSONResponse({"challenge": delivery.challenge})
        async with self._lock:
            now = asyncio.get_running_loop().time()
            self._seen = {
                key: expiry for key, expiry in self._seen.items() if expiry > now
            }
            message_id = (subscription_id, request.headers["webhook-id"])
            if message_id in self._seen:
                return Response(status_code=410)
            if subscription_id != self._id:
                return Response(status_code=503)
            if isinstance(delivery, _Occurrence):
                if delivery.name != self._subscription.name:
                    return Response(status_code=400)
                result = await self._ingest(
                    self._server.name,
                    delivery.event_id,
                    delivery.name,
                    delivery.timestamp,
                    delivery.data,
                )
                if is_err(result):
                    return Response(status_code=503)
                # A replay after a crash between the writes is deduplicated by eventId.
                if is_err(await self._set_cursor(delivery.cursor)):
                    return Response(status_code=503)
            elif isinstance(delivery, _Gap):
                if is_err(await self._set_cursor(delivery.cursor)):
                    return Response(status_code=503)
                await self._report(
                    "mcp_event_gap", "the provider cannot replay all events."
                )
            else:
                self._id = None
                self._terminated.set()
                await self._report(
                    "mcp_subscription_terminated", delivery.error.message
                )
            self._seen[message_id] = now + 600
            return Response(status_code=204)
