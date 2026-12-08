"""Value types for Bash sandbox execution."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class BashOutput:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    elapsed_sec: float


@dataclass(frozen=True, slots=True)
class SandboxMounts:
    workspace: Path
    vault_path: Path | None = None
