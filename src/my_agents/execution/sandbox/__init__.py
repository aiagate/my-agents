"""Bash sandboxes: local dev subprocess, Docker/gVisor and Apple Container microVMs.

Only the local adapter runs on the host and is not an isolation boundary. The
container adapters mount the workspace read-write at ``/workspace`` and expose a
bounded slice of the vault at ``/vault``: ``00_inbox`` and ``01_handoffs`` are
mounted directly read-write, ``USER.md`` is staged and committed back so it
cannot be deleted and does not share mount permissions with read-only sibling
files, and ``10_memory``, ``MEMORY.md`` and ``TOOLS.md`` are read-only.
"""

from my_agents.execution.models import BashResult

from .bash import (
    BashSandbox,
    create_bash_sandbox,
)
from .container import AppleContainerSandbox, DockerGVisorSandbox
from .process import validate_timeout_sec

__all__ = [
    "AppleContainerSandbox",
    "BashResult",
    "BashSandbox",
    "DockerGVisorSandbox",
    "create_bash_sandbox",
    "validate_timeout_sec",
]
