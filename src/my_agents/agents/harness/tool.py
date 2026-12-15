"""Tools shared by conversation and worker agents."""

from uuid import uuid4

from pydantic_ai import FunctionToolset, RunContext

from my_agents.execution import BashExecutor, CuaAction, CuaRunner
from my_agents.validation import NonEmpty, Timeout


def execution_tools(sandbox: BashExecutor, runner: CuaRunner | None) -> FunctionToolset:
    tools = FunctionToolset()

    @tools.tool_plain
    async def execute_bash(command: NonEmpty, timeout_sec: Timeout):
        """Run a shell command in the workspace with a positive timeout in seconds, without an upper limit."""
        return await sandbox.execute(command, timeout_sec)

    if runner is not None:

        @tools.tool
        async def run_cua(ctx: RunContext, prompt: NonEmpty, timeout_sec: Timeout, metadata: dict | None = None) -> str:
            """Use dedicated persistent Chrome. Prefer dispatch_worker(kind="cua") when available.

            Describe the goal and relevant page context. CUA handles its own approvals for consequential actions.
            Browsing, form preparation and screenshots are delegated. Never include secrets or retry a denial."""
            try:
                return (await runner.run(ctx.run_id or uuid4().hex, prompt, metadata, timeout_sec=timeout_sec)).output
            except PermissionError as exc:
                return f"PermissionError: {exc}"

    return tools


def approval_tools(gate) -> FunctionToolset:
    tools = FunctionToolset(
        instructions=(
            "Call request_approval before destructive, external or confirmation-required actions. "
            "Wait for approval before proceeding. For run_cua and dispatch_worker(kind='cua'), let the browser "
            "agent request any necessary approval directly, without asking first."
        )
    )

    @tools.tool
    async def request_approval(ctx: RunContext, action: NonEmpty, detail: str = "") -> dict:
        """Ask the user to approve an action before executing it."""
        approved = await gate.request(CuaAction(ctx.run_id or "foreground", action, {"reason": detail}))
        return {"approved": approved}

    return tools
