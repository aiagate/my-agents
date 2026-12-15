"""HTTP adapters for jobs, approvals, consolidation, schedules and incoming MCP events."""

import hashlib
import hmac
import json
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from my_agents.agents.worker.manager import BackgroundWorkerManager
from my_agents.events.models import ApprovalRequestEvent
from my_agents.execution.approval import ApprovalGate
from my_agents.interfaces.mcp import MCPEventsReceiver
from my_agents.memory import DailyConsolidation
from my_agents.scheduling import AgentScheduler, is_builtin_job, schedule_input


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


def _signature_matches(secret: str, raw_body: bytes, signature: str | None) -> bool:
    if not signature:
        return False
    provided = signature.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:]
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided.lower())


def register_api(
    app: FastAPI,
    *,
    workers: BackgroundWorkerManager,
    gate: ApprovalGate,
    consolidation: DailyConsolidation,
    scheduler: AgentScheduler | None,
    mcp_receiver: MCPEventsReceiver,
    webhook_secret: str | None,
) -> None:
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
        resolved = await gate.respond(request_id, approved)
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
        if scheduler is None:
            return []
        return [_schedule_payload(job) for job in scheduler.list_jobs()]

    @app.post("/api/schedules", status_code=201)
    async def create_schedule(payload: dict[str, Any]) -> Any:
        if scheduler is None:
            return JSONResponse(
                {"code": "scheduler_not_running", "message": "scheduler is disabled"},
                status_code=503,
            )
        try:
            created = scheduler.save_schedule(schedule_input.validate_python(payload), replace_existing=True)
        except (TypeError, ValueError) as exc:
            return JSONResponse({"code": "invalid_schedule", "message": str(exc)}, status_code=400)
        return {"job_id": created}

    # A job ID can contain "/" or be a dot segment, neither of which survives URL path handling.
    @app.delete("/api/schedules")
    @app.delete("/api/schedules/{job_id}")
    async def delete_schedule(job_id: str) -> Any:
        if scheduler is None:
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
        if webhook_secret and not _signature_matches(webhook_secret, raw_body, request.headers.get("x-mcp-signature")):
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
