"""Bash sandboxes: local dev subprocess, Docker/gVisor and Apple Container microVMs.

Only the local adapter runs on the host and is not an isolation boundary. The
container adapters mount the workspace read-write at ``/workspace`` and expose
the whole Vault read-write at ``/vault`` through one mount when the Vault path
exists as a regular directory. Vault changes are protected by Git snapshots
rather than per-path mount permissions.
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
