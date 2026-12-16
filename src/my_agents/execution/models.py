from dataclasses import dataclass


@dataclass(frozen=True)
class BashResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_ms: int
