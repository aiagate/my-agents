import asyncio
import binascii
import json
import re
from base64 import urlsafe_b64decode
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from http import HTTPStatus
from os import environ
from pathlib import Path
from typing import assert_never
from urllib.parse import urlsplit
from uuid import UUID, uuid7

import uvicorn
from cryptography.hazmat.primitives.asymmetric import ec
from flow_res import is_err
from pydantic import (
    BaseModel,
    ConfigDict,
    SecretStr,
    ValidationError,
    field_validator,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from my_agents.core.types import (
    DEFAULT_CONVERSATION_ID,
    DEFAULT_TIMELINE_LIMIT,
    AppError,
    AppErrorKind,
    TimelineItem,
    TimelineKind,
)
from my_agents.shell.engine import CharacterEngine
from my_agents.shell.llm import Llm, static_secrets
from my_agents.shell.logger import (
    IAppLogger,
    JsonlLogger,
    LogEntry,
    LogLevel,
    StderrErrorLogger,
    write_stderr,
    write_stdout,
)
from my_agents.shell.mcp import HttpMcpServer
from my_agents.shell.mcp_events import McpEventReceiver
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.push import PushSubscription, WebPushService
from my_agents.shell.settings import Settings, load_settings
from my_agents.shell.store import Store

MAX_BODY_BYTES = 64 * 1024
_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_DEFAULT_SSE_RETRY_MS = 3000
_DEFAULT_SSE_KEEPALIVE_SECONDS = 15.0
_SSE_REPLAY_BATCH_SIZE = 200


_BASE64URL = re.compile(r"^[A-Za-z0-9_-]+={0,2}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _status_for(kind: AppErrorKind) -> int:
    match kind:
        case AppErrorKind.VALIDATION:
            return HTTPStatus.UNPROCESSABLE_ENTITY
        case AppErrorKind.NOT_FOUND:
            return HTTPStatus.NOT_FOUND
        case AppErrorKind.CONFLICT:
            return HTTPStatus.CONFLICT
        case AppErrorKind.STORAGE:
            return HTTPStatus.INTERNAL_SERVER_ERROR
        case AppErrorKind.LLM:
            return HTTPStatus.BAD_GATEWAY
        case _:
            assert_never(kind)


def _error(error: AppError) -> JSONResponse:
    return JSONResponse(
        {"error": error.kind.value, "message": error.message},
        status_code=_status_for(error.kind),
    )


def _timeline_json(item: TimelineItem) -> dict[str, str | None]:
    return {
        "kind": item.kind.value,
        "content": item.content,
        "created_at": item.created_at.isoformat(),
        "item_id": item.item_id,
        "event_id": item.event_id,
        "origin": item.origin,
    }


def _cursor(raw: str) -> str:
    parsed = UUID(raw)
    if parsed.version != 7:
        raise ValueError("Cursor must be a UUIDv7.")
    return str(parsed)


def _decode_base64url(value: str) -> bytes:
    if not _BASE64URL.fullmatch(value):
        raise ValueError("invalid base64url")
    try:
        return urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64url") from exc


class _PushKeysInput(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    p256dh: str
    auth: str

    @field_validator("p256dh")
    @classmethod
    def _validate_p256dh(cls, value: str) -> str:
        raw = _decode_base64url(value)
        if len(raw) != 65:
            raise ValueError("p256dh must be 65 bytes")
        try:
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)
        except ValueError as exc:
            raise ValueError("p256dh must be a valid P-256 point") from exc
        return value

    @field_validator("auth")
    @classmethod
    def _validate_auth(cls, value: str) -> str:
        if len(_decode_base64url(value)) != 16:
            raise ValueError("auth must be 16 bytes")
        return value


class _PushSubscriptionInput(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    endpoint: str
    keys: _PushKeysInput

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        if not value or any(char.isspace() or ord(char) < 0x20 for char in value):
            raise ValueError("endpoint contains whitespace or control characters")
        parts = urlsplit(value)
        if not parts.hostname:
            raise ValueError("endpoint must include a hostname")
        if parts.scheme != "https" and not (
            parts.scheme == "http" and parts.hostname in _LOOPBACK_HOSTS
        ):
            raise ValueError("endpoint must use https or loopback http")
        if parts.username is not None or parts.password is not None:
            raise ValueError("endpoint must not include credentials")
        if parts.fragment:
            raise ValueError("endpoint must not include a fragment")
        try:
            _ = parts.port
        except ValueError as exc:
            raise ValueError("endpoint has an invalid port") from exc
        return value


def _push_subscription(raw: dict[str, object]) -> PushSubscription | None:
    try:
        parsed = _PushSubscriptionInput.model_validate(raw)
    except ValidationError:
        return None
    return PushSubscription(
        endpoint=parsed.endpoint,
        p256dh=parsed.keys.p256dh,
        auth=SecretStr(parsed.keys.auth),
        created_at=datetime.now(UTC),
    )


def _sse(item: TimelineItem, *, include_id: bool = True) -> str:
    payload = _timeline_json(item)
    if item.kind is TimelineKind.ERROR and not item.item_id:
        payload["item_id"] = str(uuid7())
    data = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    if not include_id:
        return data
    return f"id: {item.item_id}\n{data}"


async def _guard(request: Request) -> bytes | JSONResponse:
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        try:
            length = int(raw_length)
        except ValueError:
            return JSONResponse({"error": "invalid_content_length"}, status_code=400)
        if length > MAX_BODY_BYTES:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)
        chunks.append(chunk)
    return b"".join(chunks)


async def _body(request: Request) -> dict[str, object] | JSONResponse:
    guarded = await _guard(request)
    if isinstance(guarded, JSONResponse):
        return guarded
    try:
        parsed = json.loads(guarded)
    except json.JSONDecodeError, UnicodeDecodeError:
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    if not isinstance(parsed, dict):
        return JSONResponse({"error": "body_must_be_object"}, status_code=400)
    return parsed


async def _stream(
    engine: CharacterEngine,
    after_id: str | None,
    *,
    keepalive_seconds: float = _DEFAULT_SSE_KEEPALIVE_SECONDS,
    retry_ms: int = _DEFAULT_SSE_RETRY_MS,
) -> AsyncGenerator[str]:
    subscription = engine.subscribe()
    pending: asyncio.Task[TimelineItem] | None = asyncio.create_task(
        anext(subscription)
    )
    last_id = "" if after_id is None else after_id
    replayed_ids: set[str] = set()
    try:
        yield f"retry: {retry_ms}\n\n"
        if after_id is not None:
            while True:
                replayed = await asyncio.to_thread(
                    engine.get_timeline,
                    limit=_SSE_REPLAY_BATCH_SIZE,
                    after_id=last_id,
                )
                if is_err(replayed):
                    yield _sse(
                        TimelineItem(
                            TimelineKind.ERROR,
                            DEFAULT_CONVERSATION_ID,
                            replayed.error.message,
                            datetime.now(UTC),
                            item_id=str(uuid7()),
                        ),
                        include_id=False,
                    )
                    return
                for item in replayed.value:
                    if item.item_id > last_id:
                        last_id = item.item_id
                    replayed_ids.add(item.item_id)
                    yield _sse(item)
                if len(replayed.value) < _SSE_REPLAY_BATCH_SIZE:
                    break
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(subscription))
            # Use asyncio.wait instead of wait_for so a keepalive timeout never
            # cancels the underlying anext(subscription) coroutine and closes it.
            done, _ = await asyncio.wait((pending,), timeout=keepalive_seconds)
            if not done:
                yield ": keepalive\n\n"
                continue
            current = pending
            pending = None
            try:
                item = current.result()
            except StopAsyncIteration:
                return
            if item.kind is TimelineKind.STATUS or not item.item_id:
                yield _sse(item, include_id=False)
                continue
            if after_id is None:
                yield _sse(item)
                continue
            skip = (
                item.item_id in replayed_ids
                or item.item_id == last_id
                or item.item_id <= after_id
            )
            if not skip:
                if item.item_id > last_id:
                    last_id = item.item_id
                    yield _sse(item, include_id=True)
                else:
                    yield _sse(item, include_id=False)
    finally:
        if pending is not None:
            pending.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending
        await subscription.aclose()


def create_app(
    engine: CharacterEngine,
    push: WebPushService,
    *,
    web_dist_dir: Path | None = None,
    mcp_receivers: Mapping[str, McpEventReceiver] | None = None,
    sse_keepalive_seconds: float = _DEFAULT_SSE_KEEPALIVE_SECONDS,
) -> Starlette:
    receivers = dict(mcp_receivers or {})

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "my-agents"})

    async def chat(request: Request) -> Response:
        raw = await _body(request)
        if isinstance(raw, JSONResponse):
            return raw
        message = raw.get("message")
        if not isinstance(message, str):
            return JSONResponse({"error": "message_required"}, status_code=422)
        result = await engine.submit_message(message)
        if is_err(result):
            return _error(result.error)
        return JSONResponse(
            {"message_id": result.value.message_id}, status_code=HTTPStatus.ACCEPTED
        )

    async def stream(request: Request) -> Response:
        raw_cursor = request.query_params.get("since")
        if raw_cursor is None:
            raw_cursor = request.headers.get("last-event-id")
        after_id: str | None = None
        if raw_cursor is not None:
            try:
                after_id = _cursor(raw_cursor)
            except ValueError:
                return JSONResponse({"error": "invalid_since"}, status_code=400)
        return StreamingResponse(
            _stream(
                engine,
                after_id,
                keepalive_seconds=sse_keepalive_seconds,
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    async def timeline(request: Request) -> Response:
        raw_limit = request.query_params.get("limit")
        try:
            limit = DEFAULT_TIMELINE_LIMIT if raw_limit is None else int(raw_limit)
        except ValueError:
            return JSONResponse({"error": "invalid_limit"}, status_code=400)
        if limit >= 2**63 - 1:
            return JSONResponse({"error": "invalid_limit"}, status_code=400)
        raw_before = request.query_params.get("before")
        try:
            before_id = None if raw_before is None else _cursor(raw_before)
        except ValueError:
            return JSONResponse({"error": "invalid_before"}, status_code=400)
        result = await asyncio.to_thread(
            engine.get_timeline,
            limit=limit + 1 if limit > 0 else limit,
            before_id=before_id,
        )
        if is_err(result):
            return _error(result.error)
        items = result.value
        next_before = None
        if limit > 0 and len(items) > limit:
            items = items[1:]
            next_before = items[0].item_id
        return JSONResponse(
            {
                "items": [_timeline_json(item) for item in items],
                "next_before": next_before,
            }
        )

    async def vapid_public_key(_request: Request) -> JSONResponse:
        return JSONResponse({"public_key": push.public_key})

    async def subscribe_push(request: Request) -> Response:
        raw = await _body(request)
        if isinstance(raw, JSONResponse):
            return raw
        subscription = _push_subscription(raw)
        if subscription is None:
            return JSONResponse(
                {"error": "invalid_subscription"},
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            )
        result = await asyncio.to_thread(push.save_subscription, subscription)
        if is_err(result):
            return _error(result.error)
        return JSONResponse(
            {"status": "subscribed", "endpoint": subscription.endpoint},
            status_code=HTTPStatus.CREATED,
        )

    async def unsubscribe_push(request: Request) -> Response:
        raw = await _body(request)
        if isinstance(raw, JSONResponse):
            return raw
        endpoint = raw.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            return JSONResponse(
                {"error": "invalid_endpoint"},
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            )
        result = await asyncio.to_thread(push.delete_subscription, endpoint)
        if is_err(result):
            return _error(result.error)
        return JSONResponse({"deleted": result.value})

    async def index(_request: Request) -> Response:
        if web_dist_dir is not None and (web_dist_dir / "index.html").is_file():
            return FileResponse(
                web_dist_dir / "index.html", headers={"Cache-Control": "no-cache"}
            )
        return JSONResponse(
            {
                "error": "web_ui_not_built",
                "message": (
                    "Web UI is not built. Run 'cd web && npm run build' "
                    "or set WEB_DIST_DIR."
                ),
            },
            status_code=HTTPStatus.NOT_FOUND,
        )

    async def mcp_webhook(request: Request) -> Response:
        receiver = receivers.get(request.path_params["server_name"])
        if receiver is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        body = await _guard(request)
        if isinstance(body, JSONResponse):
            return body
        return await receiver.receive(request, body)

    async def run_receiver(name: str, receiver: McpEventReceiver) -> None:
        delay = 1.0

        def reset_delay() -> None:
            nonlocal delay
            delay = 1.0

        while True:
            try:
                await receiver.run(on_subscribed=reset_delay)
            except Exception as exc:
                await engine.report_error(
                    "mcp_subscription_failed",
                    AppError(
                        AppErrorKind.LLM,
                        receiver.redact(
                            f"MCP Events subscription for {name} failed: {exc}"
                        ),
                    ),
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60.0)
            else:
                return

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
        started = await engine.start()
        if is_err(started):
            engine.logger.log(
                LogEntry(LogLevel.ERROR, "server_start_failed", started.error.message)
            )
            await engine.aclose()
            raise RuntimeError(started.error.message)
        tasks = [
            asyncio.create_task(run_receiver(name, receiver))
            for name, receiver in receivers.items()
        ]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await engine.aclose()

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/chat", chat, methods=["POST"]),
        Route("/stream", stream, methods=["GET"]),
        Route("/timeline", timeline, methods=["GET"]),
        Route("/mcp/webhooks/{server_name}", mcp_webhook, methods=["POST"]),
        Route("/push/vapid-public-key", vapid_public_key, methods=["GET"]),
        Route("/push/subscriptions", subscribe_push, methods=["POST"]),
        Route("/push/subscriptions", unsubscribe_push, methods=["DELETE"]),
    ]
    if web_dist_dir is not None:
        resolved_root = web_dist_dir.resolve()

        async def static_asset(request: Request) -> Response:
            asset_path = request.path_params["asset_path"]
            candidate = (resolved_root / asset_path).resolve()
            if not candidate.is_relative_to(resolved_root) or not candidate.is_file():
                return JSONResponse({"error": "not_found"}, status_code=404)
            if asset_path == "sw.js":
                return FileResponse(
                    candidate,
                    headers={
                        "Cache-Control": "no-cache",
                        "Service-Worker-Allowed": "/",
                    },
                )
            if asset_path == "manifest.webmanifest":
                return FileResponse(
                    candidate,
                    media_type="application/manifest+json",
                    headers={"Cache-Control": "no-cache"},
                )
            return FileResponse(candidate)

        routes.append(Route("/{asset_path:path}", static_asset, methods=["GET"]))
    return Starlette(debug=False, lifespan=lifespan, routes=routes)


def serve(
    engine: CharacterEngine,
    push: WebPushService,
    host: str,
    port: int,
    *,
    web_dist_dir: Path | None = None,
    mcp_receivers: Mapping[str, McpEventReceiver] | None = None,
) -> None:
    uvicorn.run(
        create_app(
            engine, push, web_dist_dir=web_dist_dir, mcp_receivers=mcp_receivers
        ),
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=5,
    )


def _try_logger(
    path: Path | None,
    write_error: Callable[[str], None],
    *,
    redactions: Sequence[SecretStr] = (),
) -> IAppLogger | None:
    if path is None:
        return StderrErrorLogger(write_error, redactions=redactions)
    try:
        return JsonlLogger.open(path, redactions=redactions)
    except OSError as exc:
        write_error(f"Error: cannot open log file: {exc}")
        return None


def _web_dist_dir(settings: Settings) -> Path | None:
    if settings.web_dist_dir is not None:
        return settings.web_dist_dir
    default = Path(__file__).resolve().parents[4] / "web" / "dist"
    return default if (default / "index.html").is_file() else None


def _runtime(
    settings: Settings,
    logger: IAppLogger,
    *,
    base_env: Mapping[str, str],
    redactions: Sequence[SecretStr] = (),
) -> tuple[CharacterEngine, WebPushService, dict[str, McpEventReceiver]]:
    servers = settings.mcp_servers
    if is_err(servers):
        raise RuntimeError(servers.error.message)
    store = Store(settings.db_path)
    workspace = MemoryWorkspace(settings.memory_dir)
    initialized = workspace.ensure_initialized()
    if is_err(initialized):
        raise RuntimeError(initialized.error.message)
    standing = workspace.read_standing()
    if is_err(standing):
        raise RuntimeError(standing.error.message)
    llm = Llm.from_settings(
        settings,
        store=store,
        workspace=workspace,
        logger=logger,
        base_env=base_env,
    )
    if is_err(llm):
        raise RuntimeError(llm.error.message)
    push = WebPushService.from_settings(settings, store=store, logger=logger)
    if is_err(push):
        raise RuntimeError(push.error.message)
    engine = CharacterEngine(
        store,
        workspace,
        llm.value,
        settings,
        logger,
        proactive_channel=push.value.channel,
        redactions=redactions,
    )
    receivers = {
        server.name: McpEventReceiver(
            server,
            server.events,
            engine.ingest_observation,
            engine.report_error,
            store=store,
        )
        for server in servers.value
        if isinstance(server, HttpMcpServer) and server.events is not None
    }
    return engine, push.value, receivers


def run_server(
    *,
    env: Mapping[str, str] | None,
    write_output: Callable[[str], None],
    write_error: Callable[[str], None],
) -> int:
    resolved_env: Mapping[str, str] = environ if env is None else env
    loaded = load_settings(env=resolved_env, env_path=Path.cwd() / ".env")
    if is_err(loaded):
        write_error(f"Error: {loaded.error.message}")
        return 1
    settings = loaded.value
    redactions = static_secrets(settings)
    logger = _try_logger(settings.log_path, write_error, redactions=redactions)
    if logger is None:
        return 1
    try:
        try:
            engine, push, receivers = _runtime(
                settings,
                logger,
                base_env=resolved_env,
                redactions=redactions,
            )
        except RuntimeError as exc:
            write_error(f"Error: {exc}")
            return 1
        write_output(
            f"my-agents listening on http://{settings.server_host}:{settings.server_port}"
        )
        serve(
            engine,
            push,
            settings.server_host,
            settings.server_port,
            web_dist_dir=_web_dist_dir(settings),
            mcp_receivers=receivers,
        )
        return 0
    finally:
        logger.close()


def main(
    *,
    env: Mapping[str, str] | None = None,
    write_output: Callable[[str], None] = write_stdout,
    write_error: Callable[[str], None] = write_stderr,
) -> int:
    return run_server(env=env, write_output=write_output, write_error=write_error)
