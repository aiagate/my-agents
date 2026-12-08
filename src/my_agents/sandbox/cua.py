"""Isolated CuaDriver execution with Event Bus HITL approvals."""

import asyncio
import json
import logging
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from uuid import uuid4

from my_agents.bus.events import ApprovalRequestEvent, ApprovalResponseEvent
from my_agents.bus.store import EventBus
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox.bash import (
    _decode,
    _discard_streams,
    _gather_output,
    _read_stream_bounded,
    _reap,
    _stop_container,
    validate_timeout_sec,
)
from my_agents.sandbox.models import SandboxMounts

type SafetyDecision = Literal["allow", "require_confirmation", "block"]


@dataclass(frozen=True, slots=True)
class CuaAction:
    action: str
    target: str
    safety_decision: SafetyDecision = "require_confirmation"
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CuaResult:
    status: Literal["completed", "blocked", "denied", "timed_out"]
    output: str
    stderr: str = ""
    exit_code: int = 0


class ApprovalCoordinator:
    """Routes safety confirmations through the Event Bus, failing closed."""

    def __init__(
        self,
        bus: EventBus,
        *,
        default_timeout_sec: float = 60.0,
        on_request: Callable[[ApprovalRequestEvent], Awaitable[None]] | None = None,
    ) -> None:
        self._bus = bus
        self._default_timeout_sec = default_timeout_sec
        self._on_request = on_request
        self._futures: dict[str, asyncio.Future[bool]] = {}
        self._pending_events: dict[str, ApprovalRequestEvent] = {}

    async def request_approval(
        self,
        task_id: str,
        action_summary: str,
        reason: str = "",
        *,
        timeout_sec: float | None = None,
    ) -> Result[bool, AppError]:
        request_id = uuid4().hex
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._futures[request_id] = future
        event = ApprovalRequestEvent(
            request_id=request_id,
            task_id=task_id,
            action_summary=action_summary,
            reason=reason,
        )
        self._pending_events[request_id] = event
        try:
            published = await self._bus.publish(event)
            if isinstance(published, Err):
                return published
            if self._on_request is not None:
                try:
                    await self._on_request(event)
                except Exception:
                    pass
            timeout = self._default_timeout_sec if timeout_sec is None else timeout_sec
            try:
                return Ok(await asyncio.wait_for(future, timeout=timeout))
            except TimeoutError:
                return Ok(False)
        finally:
            self._futures.pop(request_id, None)
            self._pending_events.pop(request_id, None)

    def pending_requests(self) -> list[ApprovalRequestEvent]:
        return list(self._pending_events.values())

    def resolve(self, event: ApprovalResponseEvent) -> bool:
        future = self._futures.get(event.request_id)
        if future is None or future.done():
            return False
        future.set_result(bool(event.approved))
        return True

    def cancel_all(self) -> None:
        for future in self._futures.values():
            if not future.done():
                future.set_result(False)
        self._futures.clear()


class CuaDriverWorker:
    # shortcut: requires external my-agents-cua:latest image with Xvfb and cua_runner; build/bundle when deploying live GUI automation  # noqa: E501
    def __init__(
        self,
        mounts: SandboxMounts,
        bus: EventBus,
        approvals: ApprovalCoordinator,
        *,
        cua_image: str = "my-agents-cua:latest",
        max_timeout_sec: int = 600,
        max_output_bytes: int = 65536,
        display: str = ":99",
        runtime: Literal["docker", "apple_container"] = "docker",
    ) -> None:
        self._mounts = mounts
        self._bus = bus
        self._approvals = approvals
        self._cua_image = cua_image
        self._max_timeout_sec = max_timeout_sec
        self._max_output_bytes = max_output_bytes
        self._display = display
        self._runtime = runtime

    def _build_cua_command(self, action: CuaAction, container_name: str) -> list[str]:
        if self._runtime == "apple_container":
            return self.build_cua_container_command(action, container_name)
        return self.build_cua_docker_command(action, container_name)

    def build_cua_container_command(
        self, action: CuaAction, container_name: str
    ) -> list[str]:
        workspace = self._mounts.workspace.resolve()
        return [
            "container",
            "run",
            "--rm",
            "--progress",
            "none",
            "--name",
            container_name,
            "-e",
            f"DISPLAY={self._display}",
            "--workdir",
            "/workspace",
            "-v",
            f"{workspace}:/workspace:rw",
            self._cua_image,
            "python3",
            "-I",
            "-m",
            "cua_runner",
            json.dumps(asdict(action), ensure_ascii=False, default=str),
        ]

    def build_cua_docker_command(
        self, action: CuaAction, container_name: str
    ) -> list[str]:
        workspace = self._mounts.workspace.resolve()
        return [
            "docker",
            "run",
            "--rm",
            "--runtime=runsc",
            "--name",
            container_name,
            "-e",
            f"DISPLAY={self._display}",
            "--workdir",
            "/workspace",
            "-v",
            f"{workspace}:/workspace:rw",
            self._cua_image,
            "python3",
            "-I",
            "-m",
            "cua_runner",
            json.dumps(asdict(action), ensure_ascii=False, default=str),
        ]

    async def execute_action(
        self, task_id: str, action: CuaAction, timeout_sec: int
    ) -> Result[CuaResult, AppError]:
        checked = validate_timeout_sec(timeout_sec, self._max_timeout_sec)
        if isinstance(checked, Err):
            return checked
        if action.safety_decision == "block":
            return Ok(
                CuaResult(
                    status="blocked",
                    output="",
                    stderr=action.reason or "blocked by safety policy",
                    exit_code=-1,
                )
            )
        if action.safety_decision == "require_confirmation":
            approval = await self._approvals.request_approval(
                task_id, f"{action.action}: {action.target}", action.reason
            )
            if isinstance(approval, Err):
                return approval
            if not approval.value:
                return Ok(
                    CuaResult(
                        status="denied",
                        output="",
                        stderr="action denied or approval timed out",
                        exit_code=-1,
                    )
                )
        binary = "container" if self._runtime == "apple_container" else "docker"
        if shutil.which(binary) is None:
            return Err(
                AppError(
                    "sandbox_unavailable",
                    f"{binary} binary is not available for CuaDriver execution",
                )
            )

        container_name = f"my-agents-cua-{uuid4().hex[:12]}"
        cmd = self._build_cua_command(action, container_name)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            return Err(
                AppError(
                    "sandbox_exec_failed",
                    "failed to start CuaDriver container",
                    str(exc),
                )
            )
        assert proc.stdout is not None and proc.stderr is not None
        stdout_task = asyncio.create_task(
            _read_stream_bounded(proc.stdout, self._max_output_bytes)
        )
        stderr_task = asyncio.create_task(
            _read_stream_bounded(proc.stderr, self._max_output_bytes)
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=checked.value)
        except TimeoutError:
            cleanup = await self._kill_container(container_name)
            await _reap(proc)
            if isinstance(cleanup, Err):
                await _discard_streams(stdout_task, stderr_task)
                return cleanup
            stdout, stderr = await _gather_output(stdout_task, stderr_task)
            return Ok(
                CuaResult(
                    status="timed_out",
                    output=_decode(stdout),
                    stderr=_decode(stderr),
                    exit_code=-1,
                )
            )
        except asyncio.CancelledError:
            cleanup = await self._kill_container(container_name)
            if isinstance(cleanup, Err):
                logging.getLogger(__name__).warning(
                    "CuaDriver cleanup failed for %s: %s (%s)",
                    container_name,
                    cleanup.error.message,
                    cleanup.error.detail,
                )
            await _reap(proc)
            await _discard_streams(stdout_task, stderr_task)
            raise
        except OSError as exc:
            cleanup = await self._kill_container(container_name)
            await _reap(proc)
            await _discard_streams(stdout_task, stderr_task)
            detail = str(exc)
            if isinstance(cleanup, Err):
                detail += f"; cleanup: {cleanup.error.message} ({cleanup.error.detail})"
            return Err(
                AppError("sandbox_exec_failed", "CuaDriver execution failed", detail)
            )

        stdout, stderr = await _gather_output(stdout_task, stderr_task)
        return Ok(
            CuaResult(
                status="completed",
                output=_decode(stdout),
                stderr=_decode(stderr),
                exit_code=proc.returncode if proc.returncode is not None else -1,
            )
        )

    async def run(
        self,
        task_id: str,
        prompt: str,
        metadata: dict[str, Any],
        timeout_sec: int,
    ) -> Result[str, AppError]:
        result = await self.execute_action(
            task_id, self._build_action(prompt, metadata), timeout_sec
        )
        if isinstance(result, Err):
            return result
        res = result.value
        if res.status == "completed":
            if res.exit_code == 0:
                return Ok(res.output)
            return Err(
                AppError(
                    "cua_exec_failed",
                    f"CUA container exited with code {res.exit_code}",
                    res.stderr,
                )
            )
        return Err(AppError(f"cua_{res.status}", res.stderr or res.status))

    def _build_action(self, prompt: str, metadata: dict[str, Any]) -> CuaAction:
        # Untrusted .dispatch metadata can never downgrade the approval policy.
        safety: SafetyDecision = (
            "block"
            if metadata.get("safety_decision") == "block"
            else "require_confirmation"
        )
        action = metadata.get("action")
        target = metadata.get("target")
        reason = metadata.get("reason")
        extra = metadata.get("extra")
        return CuaAction(
            action=action if isinstance(action, str) and action else "run",
            target=target if isinstance(target, str) and target else prompt,
            safety_decision=safety,
            reason=reason if isinstance(reason, str) else "",
            extra=extra if isinstance(extra, dict) else {},
        )

    async def _kill_container(self, container_name: str) -> Result[None, AppError]:
        return await _stop_container(
            "container" if self._runtime == "apple_container" else "docker",
            container_name,
            delete=self._runtime == "apple_container",
        )
