"""Bash sandboxes: local dev subprocess, Docker/gVisor and Apple Container microVMs.

Only the local adapter runs on the host and is not an isolation boundary. The
container adapters mount the workspace read-write at ``/workspace`` and expose a
bounded slice of the vault at ``/vault``: ``00_inbox``, ``01_handoffs`` and
``USER.md`` are staged and committed back. Non-UTF-8 or unsafe entries are skipped,
and deletions never propagate. ``10_memory``, ``MEMORY.md`` and ``TOOLS.md`` are read-only.
"""

from my_agents.execution.models import BashResult

from .bash import (
    BashSandbox,
    LocalDevSandbox,
    create_bash_sandbox,
)
from .container import AppleContainerSandbox, DockerGVisorSandbox
from .process import validate_timeout_sec

__all__ = [
    "AppleContainerSandbox",
    "BashResult",
    "BashSandbox",
    "DockerGVisorSandbox",
    "LocalDevSandbox",
    "create_bash_sandbox",
    "validate_timeout_sec",
]
