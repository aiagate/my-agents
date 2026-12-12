"""Thin harness: system prompt, resource meter, history file, tool registry."""

from my_agents.harness.history import HistoryError, HistoryStore, validate_chat_history
from my_agents.harness.meter import ResourceMeter
from my_agents.harness.prompt import build_system_prompt
from my_agents.harness.tool import (
    BASH_TOOL_NAME,
    RegisteredTool,
    ToolHandler,
    ToolRegistry,
    bash_tool_spec,
    parse_bash_arguments,
)

__all__ = [
    "BASH_TOOL_NAME",
    "HistoryError",
    "HistoryStore",
    "RegisteredTool",
    "ResourceMeter",
    "ToolHandler",
    "ToolRegistry",
    "bash_tool_spec",
    "build_system_prompt",
    "parse_bash_arguments",
    "validate_chat_history",
]
