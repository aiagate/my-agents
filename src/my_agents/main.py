"""FastAPI entry point: PWA and AG-UI foreground session.

Run it with ``python -m my_agents.main`` or, without import side effects,
``uvicorn my_agents.main:create_app --factory``.
"""

import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from socket import socket
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.toolsets import AbstractToolset

from my_agents.agents.conversation import ForegroundSession, HistoryStore
from my_agents.agents.harness import AgentHarness
from my_agents.agents.harness.mac_calendar import calendar_tools
from my_agents.agents.llm import chat_model, chat_model_with_name
from my_agents.agents.worker.jobs import JobRecord
from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import Settings, load_settings
from my_agents.error_reporting import ErrorReporter
from my_agents.events import EventBus, HeartbeatEvent
from my_agents.events.consumer import EventConsumer
from my_agents.execution import BashExecutor
from my_agents.execution.approval import ApprovalGate, ApprovalRequest
from my_agents.execution.sandbox import create_bash_sandbox
from my_agents.interfaces.ag_ui import AgUIService
from my_agents.interfaces.ag_ui.live import worker_label
from my_agents.interfaces.api import register_api
from my_agents.interfaces.attachments import AttachmentStore
from my_agents.interfaces.mcp import MCPEventsReceiver
from my_agents.interfaces.push import Push
from my_agents.memory import DailyConsolidation, Vault
from my_agents.scheduling import AgentScheduler
from my_agents.timing import setup_local_logging

_DEFAULT_PWA_DIST = Path(__file__).resolve().parents[2] / "pwa" / "dist"


_DEFAULT_TRUSTED_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})

# The harness keeps these schedule ids in its own transient job store, so user
# schedules may reuse the same ids without replacing or deleting them.
_CONSOLIDATION_SCHEDULE_ID = "daily_consolidation"
_HEARTBEAT_SCHEDULE_ID = "heartbeat"


class _PwaFiles(StaticFiles):
    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        if path in {".", "index.html", "sw.js"}:
            response.headers["Cache-Control"] = "no-cache"
        return response


def _is_allowed_host_origin(headers: Mapping[str, str], scheme: str, allowed_hosts: set[str]) -> bool:
    """Reject DNS rebinding and cross-site hijacking before serving."""
    host_header = headers.get("host")
    if not host_header:
        return False
    try:
        hostname = urlsplit(f"http://{host_header}").hostname
    except ValueError:
        return False
    if hostname is None or hostname.lower() not in allowed_hosts:
        return False
    origin = headers.get("origin")
    if origin is None:
        return True  # non-browser clients do not send Origin
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    return parts.scheme == scheme and parts.netloc.lower() == host_header.lower()


def _validate_no_overlap(workspace_path: Path, vault_path: Path, snapshot_git_dir: Path) -> None:
    workspace = workspace_path.expanduser().resolve()
    vault = vault_path.expanduser().resolve()
    snapshots = snapshot_git_dir.expanduser().resolve()
    if workspace == vault or workspace.is_relative_to(vault) or vault.is_relative_to(workspace):
        raise ValueError("workspace_path and obsidian_vault_path must not overlap")
    if snapshots == vault or snapshots.is_relative_to(vault) or vault.is_relative_to(snapshots):
        raise ValueError("snapshot_git_dir and obsidian_vault_path must not overlap")
    if snapshots == workspace or snapshots.is_relative_to(workspace) or workspace.is_relative_to(snapshots):
        raise ValueError("snapshot_git_dir and workspace_path must not overlap")


def create_app(
    settings: Settings | None = None,
    *,
    llm: Model | None = None,
    bash_sandbox: BashExecutor | None = None,
    bus: EventBus | None = None,
    history: HistoryStore | None = None,
    worker_llm: Model | None = None,
    consolidation_l1_llm: Model | None = None,
    consolidation_l2_llm: Model | None = None,
    toolsets: tuple[AbstractToolset, ...] = (),
    allowed_hosts: set[str] | None = None,
    enable_scheduler: bool = True,
    pwa_dist_dir: Path | None = None,
) -> FastAPI:
    app_settings = load_settings() if settings is None else settings
    snapshot_git_dir = app_settings.db_path.expanduser().resolve().parent / "vault_snapshots.git"
    _validate_no_overlap(app_settings.workspace_path, app_settings.obsidian_vault_path, snapshot_git_dir)
    trusted_hosts = {host.lower() for host in _DEFAULT_TRUSTED_HOSTS | (allowed_hosts or set())}
    if app_settings.public_host:
        trusted_hosts.add(app_settings.public_host.lower())

    event_bus = EventBus(app_settings.db_path) if bus is None else bus
    provider_model = chat_model(app_settings) if llm is None else None
    chat_llm = llm or provider_model
    bash = create_bash_sandbox(app_settings) if bash_sandbox is None else bash_sandbox
    vault = Vault(
        app_settings.obsidian_vault_path,
        profile_dir=app_settings.agent_profile_dir,
        snapshot_git_dir=snapshot_git_dir,
    )

    def consolidation_model(explicit: Model | None, configured_name: str) -> Model | None:
        if explicit is not None:
            return explicit
        name = configured_name.strip()
        if name:
            base = provider_model or (chat_llm if isinstance(chat_llm, OpenAIChatModel) else None)
            if base is not None:
                return chat_model_with_name(base, name)
        return chat_llm

    consolidation = DailyConsolidation(
        vault,
        l1_model=consolidation_model(consolidation_l1_llm, app_settings.consolidation_l1_model),
        l2_model=consolidation_model(consolidation_l2_llm, app_settings.consolidation_l2_model),
    )
    store = HistoryStore(app_settings.workspace_path / "context.json") if history is None else history

    push = Push(app_settings.db_path, app_settings.push_subject) if app_settings.push_subject else None

    async def notify_approval(event: ApprovalRequest) -> None:
        ag_ui_service.approval_requested(event)
        if push:
            push.notify("approval", event.request_id)

    gate = ApprovalGate(on_request=notify_approval)
    harness = AgentHarness(app_settings, bash, vault)
    jobs = SQLiteJobStore(app_settings.db_path)
    workers = BackgroundWorkerManager(event_bus.publish, harness, worker_llm or chat_llm, jobs=jobs, approval_gate=gate)

    scheduler = AgentScheduler(
        event_bus.publish, app_settings.db_path.with_name(f"{app_settings.db_path.stem}_scheduler.db")
    )
    if app_settings.mac_calendar_enabled:
        toolsets = (*toolsets, calendar_tools())
    session = ForegroundSession(
        harness,
        chat_llm,
        store,
        worker_manager=workers,
        bus=event_bus,
        scheduler=scheduler if enable_scheduler else None,
        toolsets=toolsets,
        approval_gate=gate,
        vault=vault,
    )
    attachments = AttachmentStore(app_settings.workspace_path, agent_workspace_path=bash.agent_workspace_path)
    consumer = EventConsumer(event_bus, session.handle_event)
    ag_ui_service = AgUIService(
        session,
        configured=chat_llm is not None,
        attachments=attachments,
    )

    errors = ErrorReporter(app_settings.error_webhook_file, app_settings.db_path.with_name("error-events.jsonl"))
    ag_ui_service.on_error = errors.report
    consumer.on_error = errors.report

    def worker_status(job: JobRecord, status: str) -> None:
        if status == "failed":
            errors.report("worker_failed")
        ag_ui_service.live.worker_status(job.job_id, worker_label(str(job.payload.get("prompt", ""))), status)
        if push and status in ("completed", "failed"):
            push.notify(status, job.job_id)
        elif push and status == "cancelled" and not ag_ui_service.live.closing:
            push.notify("error", job.job_id)

    workers.on_status = worker_status
    mcp_receiver = MCPEventsReceiver(event_bus.publish)

    async def heartbeat() -> None:
        # The trigger carries no state: the foreground session reads the current
        # time, conversation and unfinished work when it starts its check.
        await event_bus.publish(HeartbeatEvent())

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        ag_ui_service.live.closing = False
        if push:
            session.on_finish = push.turn_finished
        vault.ensure_initialized()
        await event_bus.start()
        if enable_scheduler:
            scheduler.add_cron_job(
                _CONSOLIDATION_SCHEDULE_ID,
                hour=3,
                callback=consolidation.run,
                builtin=True,
            )
            if chat_llm is not None:
                scheduler.add_interval_job(
                    _HEARTBEAT_SCHEDULE_ID,
                    seconds=app_settings.heartbeat_interval_sec,
                    callback=heartbeat,
                    builtin=True,
                )
            scheduler.start()
        try:
            await workers.start()
            await consumer.start()
            yield
        finally:
            # Stop new work first, then release waiters, then drain, then the bus.
            if enable_scheduler:
                scheduler.stop()
            session.on_finish = None
            await ag_ui_service.close()
            await consumer.stop()
            await workers.stop()
            await jobs.close()
            gate.cancel_all()
            if push:
                await asyncio.gather(*push.tasks)
            await asyncio.gather(*errors.tasks)
            await event_bus.close()
            if provider_model is not None:
                await provider_model.client.close()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = app_settings
    app.state.bus = event_bus
    app.state.consumer = consumer
    app.state.scheduler = scheduler
    app.state.scheduler_enabled = enable_scheduler
    app.state.consolidation = consolidation
    app.state.workers = workers
    app.state.session = session
    app.state.approvals = gate
    app.state.mcp_receiver = mcp_receiver
    app.state.history = store
    app.state.ag_ui = ag_ui_service

    @app.middleware("http")
    async def guard_host_origin(request: Request, call_next: Callable[[Request], Any]) -> Any:
        if not app_settings.dev_allow_insecure_host_origin and not _is_allowed_host_origin(
            request.headers, request.url.scheme, trusted_hosts
        ):
            return JSONResponse(
                {"code": "forbidden", "message": "host or origin is not allowed"},
                status_code=403,
            )
        try:
            response = await call_next(request)
        except Exception as exc:
            errors.report("http_exception", exc)
            raise
        if response.status_code >= 500:
            errors.report(f"http_{response.status_code}")
        return response

    if app_settings.dev_allow_insecure_host_origin:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    if push:
        app.include_router(push.router())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> RedirectResponse:
        return RedirectResponse(url="/pwa/", status_code=307)

    @app.post("/ag-ui")
    async def ag_ui_endpoint(request: Request) -> Response:
        return await ag_ui_service.handle_request(request)

    @app.get("/ag-ui/connect")
    async def ag_ui_connect() -> Response:
        return ag_ui_service.connect()

    @app.post("/ag-ui/turns/{turn_id}/stop")
    async def ag_ui_stop(turn_id: str) -> Response:
        return await ag_ui_service.stop(turn_id)

    @app.get("/ag-ui/threads/main/messages")
    async def ag_ui_thread_messages() -> Response:
        return ag_ui_service.messages()

    @app.get("/ag-ui/threads/main/screenshots/{key}")
    async def ag_ui_screenshot(key: str) -> Response:
        return ag_ui_service.screenshot(key)

    register_api(
        app,
        workers=workers,
        gate=gate,
        consolidation=consolidation,
        scheduler=scheduler if enable_scheduler else None,
        mcp_receiver=mcp_receiver,
        webhook_secret=app_settings.mcp_webhook_secret,
        attachments=attachments,
    )

    resolved_pwa_dir = _DEFAULT_PWA_DIST if pwa_dist_dir is None else pwa_dist_dir
    if (resolved_pwa_dir / "index.html").is_file():

        @app.get("/pwa", include_in_schema=False)
        async def pwa_redirect() -> RedirectResponse:
            return RedirectResponse(url="/pwa/", status_code=307)

        app.mount("/pwa", _PwaFiles(directory=str(resolved_pwa_dir), html=True), name="pwa")
    else:

        @app.get("/pwa", include_in_schema=False)
        @app.get("/pwa/", include_in_schema=False)
        async def pwa_not_built() -> JSONResponse:
            return JSONResponse(
                {
                    "code": "pwa_not_built",
                    "message": "Build the PWA first: cd pwa && npm install && npm run build",
                },
                status_code=503,
            )

    return app


def main() -> None:
    setup_local_logging()
    settings = load_settings()
    app = create_app(settings)

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: list[socket] | None = None) -> None:
            # Uvicorn drains HTTP requests before lifespan teardown. End the
            # open subscriptions first, otherwise shutdown waits indefinitely.
            await app.state.ag_ui.close()
            await super().shutdown(sockets)

    Server(uvicorn.Config(app, host=settings.host, port=settings.port)).run()


if __name__ == "__main__":
    main()
