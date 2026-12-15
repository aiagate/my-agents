from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BashResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_ms: int


@dataclass(frozen=True)
class CuaAction:
    task_id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CuaResult:
    output: str
    denied: bool = False
