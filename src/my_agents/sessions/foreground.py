"""Single foreground session: bus events in, thin-harness turns out."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from my_agents.bus import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    Event,
    EventBus,
    HeartbeatEvent,
    McpNotificationEvent,
    ScheduledTaskEvent,
    UserMessageEvent,
    WorkerCompletedEvent,
)
from my_agents.config import Settings
from my_agents.harness import (
    HistoryStore,
    ResourceMeter,
    build_env_prompt,
    compose_system_prompt,
    dispatch_tool_call,
    get_tool_specs,
    validate_chat_history,
)
from my_agents.llm import LLMClient, ToolCall
from my_agents.memory import VaultAdapter, VaultRole
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import ApprovalCoordinator, BashSandbox
from my_agents.sessions.background import BackgroundWorkerManager
from my_agents.voice.providers import VoiceLLMProvider

type OutboundSender = Callable[[dict[str, Any]], Awaitable[None]]

_LOG = logging.getLogger(__name__)


def _error_payload(error: AppError) -> dict[str, Any]:
    return {"type": "error", "code": error.code, "message": error.message}


def _backup_is_unsafe(path: Path, workspace: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        return path.parent.resolve().is_relative_to(
            workspace
        ) or path.resolve().is_relative_to(workspace)
    except OSError:
        return True


def _history_backup_path(settings: Settings, workspace: Path) -> Path:
    # Name it per database and workspace so parallel sessions never share a backup.
    candidate = settings.db_path.resolve().parent / (
        f".{settings.db_path.stem}-{workspace.name}_history.json.bak"
    )
    if _backup_is_unsafe(candidate, workspace):
        candidate = workspace.parent / f".{workspace.name}_history.json.bak"
    if _backup_is_unsafe(candidate, workspace):
        raise ValueError(
            "history backup must be outside the workspace;"
            " set DB_PATH outside WORKSPACE_PATH"
        )
    return candidate


class ForegroundSession:
    def __init__(
        self,
        settings: Settings,
        bus: EventBus,
        llm_client: LLMClient,
        sandbox: BashSandbox,
        sender: OutboundSender,
        max_tool_rounds: int = 20,
        *,
        vault: VaultAdapter | None = None,
        workers: BackgroundWorkerManager | None = None,
        approvals: ApprovalCoordinator | None = None,
    ) -> None:
        self._bus = bus
        self._llm = llm_client
        self._sandbox = sandbox
        self._sender = sender
        self._max_tool_rounds = max_tool_rounds
        self._workers = workers
        self._approvals = approvals

        workspace_path = settings.workspace_path
        self._workspace_path = workspace_path
        workspace_path.mkdir(parents=True, exist_ok=True)
        workspace_resolved = workspace_path.resolve()
        history_path = workspace_path / "history.json"
        backup_path = _history_backup_path(settings, workspace_resolved)
        self._history = HistoryStore(history_path, backup_path=backup_path)
        self._meter = ResourceMeter(
            settings.max_context_tokens,
            settings.input_cost_per_1m,
            settings.output_cost_per_1m,
        )
        self._vault = (
            vault
            if vault is not None
            else VaultAdapter(settings.obsidian_vault_path, VaultRole.SESSION)
        )
        self._env_prompt = build_env_prompt(
            self._sandbox.agent_workspace_path,
            self._sandbox.agent_workspace_path / "history.json",
            self._sandbox.agent_vault_path,
            dispatch_enabled=self._workers is not None,
            dispatch_command=(
                self._sandbox.dispatch_command if self._workers is not None else None
            ),
        )
        loaded = self._vault.read_memory_index()
        self._system_prompt = compose_system_prompt(
            self._env_prompt, loaded.value if isinstance(loaded, Ok) else None
        )
        self._task: asyncio.Task[None] | None = None
        # Text and voice turns share one history.json; serialize both paths.
        self._turn_lock = asyncio.Lock()

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _run(self) -> None:
        while True:
            event = await self._bus.next_event()
            started = await self._bus.mark_in_progress(event.event_id)
            if isinstance(started, Err):
                await self._send(_error_payload(started.error))
                continue
            try:
                await self._handle_event(event)
            except asyncio.CancelledError:
                res = await asyncio.shield(self._bus.mark_interrupted(event.event_id))
                if isinstance(res, Err):
                    _LOG.warning(
                        "failed to mark event %s interrupted: %s",
                        event.event_id,
                        res.error,
                    )
                raise
            except Exception as exc:  # a broken turn must not kill the session
                await self._send(_error_payload(AppError("internal_error", str(exc))))
            else:
                processed = await self._bus.mark_processed(event.event_id)
                if isinstance(processed, Err):
                    await self._send(_error_payload(processed.error))

    async def _handle_event(self, event: Event) -> None:
        match event:
            case UserMessageEvent(text=text):
                await self._run_turn(text)
            case ScheduledTaskEvent(job_id=job_id, prompt=prompt):
                await self._run_turn(f"[Scheduled Task: {job_id}]\n{prompt}")
            case HeartbeatEvent(summary=summary, diff=diff):
                await self._run_turn(
                    f"[Heartbeat Alert]\nSummary: {summary}\nDiff:\n{diff}"
                )
            case WorkerCompletedEvent(
                task_id=task_id,
                kind=kind,
                status=status,
                summary=summary,
                inbox_path=inbox_path,
            ):
                await self._send(
                    {
                        "type": "worker_completed",
                        "task_id": task_id,
                        "kind": kind,
                        "status": status,
                        "summary": summary,
                        "inbox_path": inbox_path,
                    }
                )
                await self._run_turn(
                    f"[Worker Completed: {task_id} ({kind}/{status})]\n"
                    f"Summary: {summary}\nInbox: {self._agent_inbox_path(inbox_path)}"
                )
            case McpNotificationEvent(
                source=source,
                event_name=event_name,
                summary=summary,
                payload=payload,
            ):
                await self._send(
                    {
                        "type": "mcp_notification",
                        "source": source,
                        "event_name": event_name,
                        "summary": summary,
                        "payload": payload,
                    }
                )
                await self._run_turn(
                    f"[MCP Notification: {source}/{event_name}]\n"
                    f"Summary: {summary}\n"
                    f"Payload: {json.dumps(payload, ensure_ascii=False)}"
                )
            case ApprovalRequestEvent(
                request_id=request_id,
                task_id=task_id,
                action_summary=action_summary,
                reason=reason,
            ):
                # The coordinator already broadcast this on the way in; never block.
                if self._approvals is None:
                    await self._send(
                        {
                            "type": "approval_request",
                            "request_id": request_id,
                            "task_id": task_id,
                            "action_summary": action_summary,
                            "reason": reason,
                        }
                    )
            case ApprovalResponseEvent():
                if self._approvals is not None:
                    self._approvals.resolve(event)
            case _:
                return

    def _agent_inbox_path(self, inbox_path: str) -> str:
        if not inbox_path or self._sandbox.agent_vault_path is None:
            return inbox_path
        candidate = Path(inbox_path)
        if not candidate.is_absolute():
            return inbox_path
        try:
            relative = candidate.resolve().relative_to(self._vault.root)
        except (OSError, ValueError):
            return inbox_path
        return (self._sandbox.agent_vault_path / relative).as_posix()

    async def _send(self, payload: dict[str, Any]) -> None:
        await self._sender(payload)

    async def _history_messages(
        self, *, report_errors: bool = True
    ) -> list[dict[str, Any]] | None:
        loaded = self._history.load()
        if isinstance(loaded, Err):
            if report_errors:
                await self._send(_error_payload(loaded.error))
            restored = self._history.restore_backup()
            if isinstance(restored, Err):
                if report_errors:
                    await self._send(_error_payload(restored.error))
                return None
            return restored.value

        history = loaded.value
        validated = validate_chat_history(history)
        if isinstance(validated, Ok):
            return history
        if report_errors:
            await self._send(_error_payload(validated.error))
        restored = self._history.restore_backup()
        if isinstance(restored, Err):
            if report_errors:
                await self._send(_error_payload(restored.error))
            return None
        return restored.value

    async def _run_turn(self, text: str) -> None:
        async with self._turn_lock:
            await self._execute_turn(text)

    async def run_voice_turn(
        self, transcript: str, *, custom_llm: VoiceLLMProvider | None = None
    ) -> Result[str, AppError]:
        """Run a voice transcript through the one shared session history."""
        async with self._turn_lock:
            if custom_llm is None:
                # Same path as text: memory, history, meter, tools, dispatch.
                return await self._execute_turn(
                    transcript, emit_assistant_message=False, report_errors=False
                )
            loaded = self._vault.read_memory_index()
            if isinstance(loaded, Err):
                return Err(loaded.error)
            system_msg = {
                "role": "system",
                "content": compose_system_prompt(self._env_prompt, loaded.value),
            }
            history = await self._history_messages(report_errors=False)
            if history is None:
                return Err(AppError("history_unavailable", "history is not available"))
            result = await custom_llm.generate(
                transcript, history=[system_msg, *history]
            )
            if isinstance(result, Err):
                return Err(result.error)
            appended = self._history.append(
                {"role": "user", "content": transcript},
                {"role": "assistant", "content": result.value},
            )
            if isinstance(appended, Err):
                return Err(appended.error)
            return Ok(result.value)

    async def _execute_turn(
        self,
        text: str,
        *,
        emit_assistant_message: bool = True,
        report_errors: bool = True,
    ) -> Result[str, AppError]:
        # Re-read every turn so a daily batch reaches this live session too.
        loaded = self._vault.read_memory_index()
        if isinstance(loaded, Err):
            if report_errors:
                await self._send(_error_payload(loaded.error))
            return Err(loaded.error)
        self._system_prompt = compose_system_prompt(self._env_prompt, loaded.value)
        history = await self._history_messages(report_errors=report_errors)
        if history is None:
            return Err(AppError("history_unavailable", "history is not available"))
        turn_started = time.monotonic()

        user_content = f"[{self._meter.format()}]\n{text}"
        appended = self._history.append({"role": "user", "content": user_content})
        if isinstance(appended, Err):
            if report_errors:
                await self._send(_error_payload(appended.error))
            return Err(appended.error)

        try:
            for _ in range(self._max_tool_rounds):
                history = await self._history_messages(report_errors=report_errors)
                if history is None:
                    return Err(
                        AppError("history_unavailable", "history is not available")
                    )
                meter_line = self._meter.format(time.monotonic() - turn_started)
                messages = [
                    {
                        "role": "system",
                        "content": (
                            f"{self._system_prompt}\n\nCurrent Turn Meter: {meter_line}"
                        ),
                    },
                    *history,
                ]
                result = await self._llm.chat(messages=messages, tools=get_tool_specs())
                if isinstance(result, Err):
                    if report_errors:
                        await self._send(_error_payload(result.error))
                    return Err(result.error)

                response = result.value
                self._meter.record_usage(
                    response.prompt_tokens,
                    response.completion_tokens,
                    response.total_tokens,
                )
                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content,
                }
                if response.tool_calls:
                    assistant_message["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments, ensure_ascii=False
                                ),
                            },
                        }
                        for call in response.tool_calls
                    ]
                appended = self._history.append(assistant_message)
                if isinstance(appended, Err):
                    if report_errors:
                        await self._send(_error_payload(appended.error))
                    return Err(appended.error)

                if not response.tool_calls:
                    if emit_assistant_message:
                        await self._send(
                            {
                                "type": "assistant_message",
                                "text": response.content,
                                "meter": self._meter.format(),
                            }
                        )
                    return Ok(response.content)

                for call in response.tool_calls:
                    if not await self._run_tool(call):
                        return Err(
                            AppError(
                                "tool_failed", "tool result could not be persisted"
                            )
                        )
        except asyncio.CancelledError:
            # A cancel mid-tool leaves an unpaired assistant tool_calls group; the
            # next turn would be unsendable, so restore the last valid history.
            loaded = self._history.load()
            if isinstance(loaded, Ok) and isinstance(
                validate_chat_history(loaded.value), Err
            ):
                self._history.restore_backup()
            raise

        error = AppError(
            "max_tool_rounds",
            f"turn exceeded {self._max_tool_rounds} tool rounds",
        )
        if report_errors:
            await self._send(_error_payload(error))
        return Err(error)

    async def _run_tool(self, call: ToolCall) -> bool:
        result = await dispatch_tool_call(call, self._sandbox)
        exit_code: int | None = None
        timed_out = False
        ok = False
        if isinstance(result, Ok):
            output = result.value
            exit_code = output.exit_code
            timed_out = output.timed_out
            ok = exit_code == 0 and not timed_out
            content = json.dumps(
                {
                    "stdout": output.stdout,
                    "stderr": output.stderr,
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "elapsed_sec": round(output.elapsed_sec, 3),
                },
                ensure_ascii=False,
            )
        else:
            content = f"{result.error.code}: {result.error.message}"

        if self._workers is not None and call.name == "execute_bash":
            drained = await self._workers.drain_dispatch_dir(
                self._workspace_path / ".dispatch"
            )
            if isinstance(drained, Err):
                content += (
                    "\n[background_dispatch_error: "
                    f"{drained.error.code}: {drained.error.message}]"
                )
            else:
                report = drained.value
                if report.spawned:
                    content += (
                        f"\n[background_dispatched: {', '.join(report.spawned)}]"
                        " (running asynchronously; result will arrive via "
                        "Worker Completed event)"
                    )
                if report.rejected:
                    content += (
                        "\n[background_dispatch_rejected: "
                        f"{', '.join(report.rejected)}]"
                    )

        appended = self._history.append(
            {"role": "tool", "tool_call_id": call.id, "content": content}
        )
        if isinstance(appended, Err):
            await self._send(_error_payload(appended.error))
            return False
        # Persist before the WS round-trip so a slow client cannot hold the turn.
        await self._send(
            {
                "type": "tool_event",
                "tool": call.name,
                "command": call.arguments.get("command", ""),
                "exit_code": exit_code,
                "timed_out": timed_out,
                "ok": ok,
            }
        )
        return True
