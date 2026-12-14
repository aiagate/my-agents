"""Tools shared by conversation and worker agents."""

from typing import Annotated
from uuid import uuid4

from pydantic import Field
from pydantic_ai import FunctionToolset, RunContext

from my_agents.sandbox import BashSandbox, CuaRunner

Timeout = Annotated[int, Field(strict=True, gt=0)]
NonEmpty = Annotated[str, Field(pattern=r"\S")]


def execution_tools(sandbox: BashSandbox, runner: CuaRunner | None) -> FunctionToolset:
    tools = FunctionToolset()

    @tools.tool_plain
    async def execute_bash(command: NonEmpty, timeout_sec: Timeout):
        """Run a shell command in the workspace with a positive timeout in seconds, without an upper limit."""
        return await sandbox.execute(command, timeout_sec)

    if runner is not None:

        @tools.tool
        async def run_cua(ctx: RunContext, prompt: NonEmpty, timeout_sec: Timeout, metadata: dict | None = None) -> str:
            """Run a computer-use action through the approval gate."""
            try:
                return (await runner.run(ctx.run_id or uuid4().hex, prompt, metadata, timeout_sec=timeout_sec)).output
            except PermissionError as exc:
                return f"PermissionError: {exc}"

    return tools
