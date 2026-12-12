"""Generic tool registry plus the standard ``execute_bash`` spec and parser."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

ToolHandler = Callable[[dict[str, Any]], Awaitable[Any] | Any]


@dataclass(slots=True)
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        self._tools[name] = RegisteredTool(name, description, parameters, handler)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_names(self) -> list[str]:
        return list(self._tools)

    def get_tool_specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any] | str) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"unknown tool: {name}")
        parsed = _parse_arguments(arguments)
        result = tool.handler(parsed)
        if isinstance(result, Awaitable):
            return await result
        return result


def _parse_arguments(arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, str):
        value = json.loads(arguments) if arguments.strip() else {}
    else:
        value = arguments
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value


BASH_TOOL_NAME = "execute_bash"


def bash_tool_spec() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": BASH_TOOL_NAME,
            "description": "Run a shell command in the workspace.",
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
                        "description": "Positive timeout in seconds; there is no upper limit.",
                    },
                },
                "required": ["command", "timeout_sec"],
            },
        },
    }


def parse_bash_arguments(args: dict[str, Any] | str) -> tuple[str, int]:
    """Parse ``execute_bash`` arguments; ``timeout_sec`` is required."""
    values = _parse_arguments(args)
    command = values.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    timeout_sec = values.get("timeout_sec")
    if timeout_sec is None:
        raise ValueError("timeout_sec is required")
    if (
        not isinstance(timeout_sec, int)
        or isinstance(timeout_sec, bool)
        or timeout_sec <= 0
    ):
        raise ValueError("timeout_sec must be a positive integer")
    return command, timeout_sec
