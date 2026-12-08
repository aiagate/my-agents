"""Single public tool: execute_bash(command, timeout_sec)."""

from typing import Any, Protocol

from my_agents.llm import ToolCall
from my_agents.result import AppError, Err, Result

EXECUTE_BASH_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "execute_bash",
        "description": (
            "Run a shell command in the workspace. timeout_sec is required on "
            "every call and is chosen by the model."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Timeout in seconds for this call.",
                },
            },
            "required": ["command", "timeout_sec"],
            "additionalProperties": False,
        },
    },
}


def get_tool_specs() -> list[dict[str, Any]]:
    return [EXECUTE_BASH_TOOL_SPEC]


class BashRunner[T](Protocol):
    async def execute(self, command: str, timeout_sec: int) -> Result[T, AppError]: ...


async def dispatch_tool_call[T](
    tool_call: ToolCall, runner: BashRunner[T]
) -> Result[T, AppError]:
    if tool_call.name != "execute_bash":
        return Err(AppError("unknown_tool", f"unsupported tool: {tool_call.name}"))
    command = tool_call.arguments.get("command")
    timeout_sec = tool_call.arguments.get("timeout_sec")
    if not isinstance(command, str) or not command.strip():
        return Err(AppError("invalid_tool_args", "command must be a non-empty string"))
    if (
        not isinstance(timeout_sec, int)
        or isinstance(timeout_sec, bool)
        or timeout_sec <= 0
    ):
        return Err(
            AppError("invalid_tool_args", "timeout_sec must be a positive integer")
        )
    return await runner.execute(command, timeout_sec)
