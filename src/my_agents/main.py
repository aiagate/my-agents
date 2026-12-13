"""FastAPI entry point: PWA and AG-UI foreground session.

Run it with ``python -m my_agents.main`` or, without import side effects,
``uvicorn my_agents.main:create_app --factory``.
"""

import asyncio
import hashlib
import hmac
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from os import stat_result
from pathlib import Path
from socket import socket
from typing import Any, TypeGuard
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from my_agents.ag_ui import AgUIService
from my_agents.bus import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    EventBus,
    JobRecord,
)
from my_agents.config import Settings, load_settings
from my_agents.harness import HistoryStore
from my_agents.llm import LLMClient, OpenAICompatibleLLMClient
from my_agents.mcp import MCPEventsReceiver
from my_agents.memory import DailyConsolidation, Vault, VaultRole
from my_agents.push import Push
from my_agents.sandbox import ApprovalGate, BashSandbox, CuaRunner, create_bash_sandbox
from my_agents.sandbox.bash import AppleContainerSandbox, DockerGVisorSandbox, mounted_vault_notes
from my_agents.sessions import (
    AgentScheduler,
    BackgroundWorkerManager,
    ForegroundSession,
    HeartbeatMonitor,
    is_builtin_job,
)

_DEFAULT_PWA_DIST = Path(__file__).resolve().parents[2] / "pwa" / "dist"


def _approval_payload(event: ApprovalRequestEvent) -> dict[str, Any]:
    return {
        "type": "approval_request",
        "request_id": event.request_id,
        "task_id": event.task_id,
        "action_summary": event.action_summary,
        "reason": event.reason,
    }


def _schedule_payload(job: Any) -> dict[str, Any]:
    next_run = getattr(job, "next_run_time", None)
    return {
        "job_id": job.id,
        "trigger": str(job.trigger),
        "next_run_time": next_run.isoformat() if next_run is not None else None,
        "builtin": is_builtin_job(job),
    }


def _is_int_in_range(value: Any, low: int, high: int) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


_DEFAULT_TRUSTED_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})

# The harness keeps these schedule ids in its own transient job store, so user
# schedules may reuse the same ids without replacing or deleting them.
_CONSOLIDATION_SCHEDULE_ID = "daily_consolidation"
_HEARTBEAT_SCHEDULE_ID = "heartbeat"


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


def _signature_matches(secret: str, raw_body: bytes, signature: str | None) -> bool:
    if not signature:
        return False
    provided = signature.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:]
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided.lower())


def _parse_run_at(raw: Any) -> datetime:
    if not isinstance(raw, str):
        raise ValueError("run_at must be an ISO 8601 string")
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _note_version(info: stat_result) -> tuple[int, int, int]:
    return info.st_ino, info.st_mtime_ns, info.st_size


def _vault_snapshot(vault: Vault) -> dict[str, tuple[int, int, int]]:
    notes = {}
    for path in mounted_vault_notes(vault.root):
        try:
            notes[path.relative_to(vault.root).as_posix()] = _note_version(path.lstat())
        except OSError:
            continue
    return notes


def _validate_no_overlap(workspace_path: Path, vault_path: Path) -> None:
    workspace = workspace_path.expanduser().resolve()
    vault = vault_path.expanduser().resolve()
    if workspace == vault or workspace.is_relative_to(vault) or vault.is_relative_to(workspace):
        raise ValueError("workspace_path and obsidian_vault_path must not overlap")


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    bash_sandbox: BashSandbox | None = None,
    cua_runner: CuaRunner | None = None,
    bus: EventBus | None = None,
    history: HistoryStore | None = None,
    heartbeat_check_fn: Callable[[], Any] | None = None,
    worker_llm: LLMClient | None = None,
    allowed_hosts: set[str] | None = None,
    enable_scheduler: bool = True,
    pwa_dist_dir: Path | None = None,
) -> FastAPI:
    app_settings = load_settings() if settings is None else settings
    _validate_no_overlap(app_settings.workspace_path, app_settings.obsidian_vault_path)
    trusted_hosts = {host.lower() for host in _DEFAULT_TRUSTED_HOSTS | (allowed_hosts or set())}
    if app_settings.public_host:
        trusted_hosts.add(app_settings.public_host.lower())

    event_bus = EventBus(app_settings.db_path) if bus is None else bus
    chat_llm = OpenAICompatibleLLMClient(app_settings, timeout_sec=app_settings.llm_timeout_sec) if llm is None else llm
    bash = create_bash_sandbox(app_settings) if bash_sandbox is None else bash_sandbox
    vault = Vault(app_settings.obsidian_vault_path)
    consolidation = DailyConsolidation(Vault(app_settings.obsidian_vault_path, VaultRole.CONSOLIDATION))
    store = HistoryStore(app_settings.workspace_path / "history.json") if history is None else history

    push = Push(app_settings.db_path, app_settings.push_subject) if app_settings.push_subject else None

    async def notify_approval(event: ApprovalRequestEvent) -> None:
        ag_ui_service.approval_requested(event)
        if push:
            push.notify("承認が必要です", event.request_id)

    gate = ApprovalGate(event_bus, on_request=notify_approval)
    cua = (
        cua_runner
        if cua_runner is not None
        else CuaRunner(
            gate=gate,
            auto_approve=app_settings.cua_skip_confirmation,
        )
    )
    workers = BackgroundWorkerManager(
        event_bus, app_settings, worker_llm or chat_llm, bash, cua_runner=cua, vault=vault
    )

    session = ForegroundSession(
        app_settings,
        event_bus,
        chat_llm,
        bash,
        vault,
        store,
        worker_manager=workers,
        approval_gate=gate,
    )
    ag_ui_service = AgUIService(
        session,
        configured=llm is not None or bool(app_settings.llm_base_url.strip() and app_settings.llm_model.strip()),
    )

    def worker_status(job: JobRecord, status: str) -> None:
        ag_ui_service.live.worker_status(job, status)
        if push and status in ("completed", "failed"):
            push.notify("作業が完了しました" if status == "completed" else "作業に失敗しました", job.job_id)

    workers.on_status = worker_status
    mcp_receiver = MCPEventsReceiver(event_bus)
    scheduler = AgentScheduler(event_bus, app_settings.db_path.with_name(f"{app_settings.db_path.stem}_scheduler.db"))
    monitor = HeartbeatMonitor(event_bus, heartbeat_check_fn or (lambda: _vault_snapshot(vault)))

    if heartbeat_check_fn is None and isinstance(bash, (AppleContainerSandbox, DockerGVisorSandbox)):

        def record_write(path: Path, before: stat_result | None, after: stat_result) -> None:
            if path.suffix == ".md" and path.is_relative_to(vault.root):
                monitor.record_write(
                    path.relative_to(vault.root).as_posix(),
                    _note_version(before) if before else None,
                    _note_version(after),
                )

        bash.on_vault_write = record_write

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        ag_ui_service.live.closing = False
        vault.ensure_initialized(create_prompt_notes=True)
        await event_bus.start()
        if enable_scheduler:
            scheduler.add_cron_job(
                _CONSOLIDATION_SCHEDULE_ID,
                hour=getattr(app_settings, "consolidation_hour", 3),
                callback=consolidation.run,
                builtin=True,
            )
            scheduler.add_interval_job(
                _HEARTBEAT_SCHEDULE_ID,
                seconds=app_settings.heartbeat_interval_sec,
                callback=monitor.check_once,
                builtin=True,
            )
            scheduler.start()
        try:
            await workers.start()
            await session.start()
            yield
        finally:
            # Stop new work first, then release waiters, then drain, then the bus.
            if enable_scheduler:
                scheduler.stop()
            await ag_ui_service.close()
            await session.stop()
            await workers.stop()
            gate.cancel_all()
            if push:
                await asyncio.gather(*push.tasks)
            await event_bus.close()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = app_settings
    app.state.bus = event_bus
    app.state.scheduler = scheduler
    app.state.scheduler_enabled = enable_scheduler
    app.state.consolidation = consolidation
    app.state.workers = workers
    app.state.session = session
    app.state.approvals = gate
    app.state.cua_runner = cua
    app.state.mcp_receiver = mcp_receiver
    app.state.history = store
    app.state.ag_ui = ag_ui_service

    @app.middleware("http")
    async def guard_host_origin(request: Request, call_next: Callable[[Request], Any]) -> Any:
        if app_settings.dev_allow_insecure_host_origin:
            return await call_next(request)
        if not _is_allowed_host_origin(request.headers, request.url.scheme, trusted_hosts):
            return JSONResponse(
                {"code": "forbidden", "message": "host or origin is not allowed"},
                status_code=403,
            )
        return await call_next(request)

    if app_settings.dev_allow_insecure_host_origin:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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

    @app.get("/api/jobs")
    async def list_jobs(status: str | None = None) -> list[dict[str, Any]]:
        return [asdict(job) for job in await workers.list_jobs(status)]

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> Any:
        job = await workers.get_job(job_id)
        if job is None:
            return JSONResponse({"code": "job_not_found", "message": f"no job: {job_id}"}, status_code=404)
        return asdict(job)

    @app.post("/api/jobs", status_code=202)
    async def create_job(payload: dict[str, Any]) -> Any:
        kind = payload.get("kind")
        prompt = payload.get("prompt")
        timeout_sec = payload.get("timeout_sec")
        metadata = payload.get("metadata")
        if not isinstance(kind, str) or not isinstance(prompt, str) or not prompt.strip():
            return JSONResponse(
                {"code": "invalid_job", "message": "kind and prompt are required"},
                status_code=400,
            )
        if timeout_sec is not None and not (
            isinstance(timeout_sec, int) and not isinstance(timeout_sec, bool) and timeout_sec > 0
        ):
            return JSONResponse(
                {"code": "invalid_job", "message": "timeout_sec must be a positive integer"},
                status_code=400,
            )
        try:
            job = await workers.submit(
                "general" if kind in ("bash", "research") else kind,
                prompt,
                task_id=payload.get("task_id"),
                metadata=metadata if isinstance(metadata, dict) else None,
                timeout_sec=timeout_sec,
            )
        except ValueError as exc:
            return JSONResponse({"code": "invalid_job", "message": str(exc)}, status_code=400)
        return asdict(job)

    @app.get("/api/approvals")
    async def list_approvals() -> list[dict[str, Any]]:
        return [_approval_payload(event) for event in gate.pending_requests()]

    @app.post("/api/approvals")
    async def respond_approval(payload: dict[str, Any]) -> Any:
        request_id = payload.get("request_id")
        approved = payload.get("approved")
        if not isinstance(request_id, str) or not request_id.strip():
            return JSONResponse(
                {"code": "invalid_approval", "message": "request_id is required"},
                status_code=400,
            )
        if not isinstance(approved, bool):
            return JSONResponse(
                {"code": "invalid_approval", "message": "approved must be a boolean"},
                status_code=400,
            )
        await event_bus.publish(ApprovalResponseEvent(request_id=request_id, approved=approved))
        resolved = gate.resolve(request_id, approved)
        return {"request_id": request_id, "approved": approved, "resolved": resolved}

    @app.post("/api/consolidation/run")
    async def run_consolidation() -> Any:
        try:
            report = await consolidation.run()
        except (OSError, ValueError) as exc:
            return JSONResponse({"code": "consolidation_failed", "message": str(exc)}, status_code=500)
        return asdict(report)

    @app.get("/api/schedules")
    async def list_schedules() -> list[dict[str, Any]]:
        if not enable_scheduler:
            return []
        return [_schedule_payload(job) for job in scheduler.list_jobs()]

    @app.post("/api/schedules", status_code=201)
    async def create_schedule(payload: dict[str, Any]) -> Any:
        if not enable_scheduler:
            return JSONResponse(
                {"code": "scheduler_not_running", "message": "scheduler is disabled"},
                status_code=503,
            )
        job_id = payload.get("job_id")
        prompt = payload.get("prompt")
        if not isinstance(job_id, str) or not job_id.strip():
            return JSONResponse({"code": "invalid_schedule", "message": "job_id is required"}, status_code=400)
        if not isinstance(prompt, str) or not prompt.strip():
            return JSONResponse({"code": "invalid_schedule", "message": "prompt is required"}, status_code=400)
        # A built-in id is kept by the harness in another store, so the user job
        # can keep the requested id without replacing or deleting it.
        job_id = job_id.strip()
        try:
            if "run_at" in payload:
                run_at = _parse_run_at(payload["run_at"])
                created = scheduler.add_once_job(job_id, run_at, prompt)
            else:
                hour = payload.get("hour")
                minute = payload.get("minute", 0)
                if not _is_int_in_range(hour, 0, 23) or not _is_int_in_range(minute, 0, 59):
                    return JSONResponse(
                        {
                            "code": "invalid_schedule",
                            "message": "hour (0-23) and minute (0-59) are required",
                        },
                        status_code=400,
                    )
                created = scheduler.add_cron_job(job_id, hour=hour, minute=minute, prompt=prompt)
        except (TypeError, ValueError) as exc:
            return JSONResponse({"code": "invalid_schedule", "message": str(exc)}, status_code=400)
        return {"job_id": created}

    # A job ID can contain "/" or be a dot segment, neither of which survives URL path handling.
    @app.delete("/api/schedules")
    @app.delete("/api/schedules/{job_id}")
    async def delete_schedule(job_id: str) -> Any:
        if not enable_scheduler:
            return JSONResponse(
                {"code": "scheduler_not_running", "message": "scheduler is disabled"},
                status_code=503,
            )
        requested = job_id.strip()
        if requested not in {job.id for job in scheduler.list_jobs(builtin=False)}:
            return JSONResponse(
                {"code": "schedule_not_found", "message": f"no schedule: {job_id}"},
                status_code=404,
            )
        # Built-in jobs live in another store, so only the user copy is removed.
        scheduler.remove_job(requested)
        return {"job_id": job_id, "removed": True}

    @app.post("/api/mcp/webhook")
    @app.post("/mcp/events", include_in_schema=False)
    async def receive_mcp_webhook(request: Request) -> Any:
        raw_body = await request.body()
        # Signature verification is opt-in: only when a secret is configured.
        if app_settings.mcp_webhook_secret and not _signature_matches(
            app_settings.mcp_webhook_secret, raw_body, request.headers.get("x-mcp-signature")
        ):
            return JSONResponse(
                {"code": "invalid_signature", "message": "MCP webhook signature is missing or invalid"},
                status_code=401,
            )
        try:
            payload = json.loads(raw_body)
        except (TypeError, ValueError):
            return JSONResponse({"code": "invalid_json", "message": "body must be JSON"}, status_code=400)
        try:
            event = await mcp_receiver.receive_webhook(payload)
        except ValueError as exc:
            return JSONResponse({"code": "invalid_payload", "message": str(exc)}, status_code=400)
        return JSONResponse({"status": "accepted", "event_id": event.event_id}, status_code=202)

    resolved_pwa_dir = _DEFAULT_PWA_DIST if pwa_dist_dir is None else pwa_dist_dir
    if (resolved_pwa_dir / "index.html").is_file():

        @app.get("/pwa", include_in_schema=False)
        async def pwa_redirect() -> RedirectResponse:
            return RedirectResponse(url="/pwa/", status_code=307)

        app.mount("/pwa", StaticFiles(directory=str(resolved_pwa_dir), html=True), name="pwa")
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
