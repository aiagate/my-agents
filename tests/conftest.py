import os
from collections.abc import Iterator
from pathlib import Path

import pytest

_SETTINGS_ENV_KEYS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LIGHT_LLM_MODEL",
    "OBSIDIAN_VAULT_PATH",
    "WORKSPACE_PATH",
    "DB_PATH",
    "SANDBOX_MODE",
    "DOCKER_IMAGE",
    "CUA_DOCKER_IMAGE",
    "MAX_CONTEXT_TOKENS",
    "INPUT_COST_PER_1M",
    "OUTPUT_COST_PER_1M",
    "MAX_BASH_TIMEOUT_SEC",
    "HEARTBEAT_INTERVAL_SEC",
    "CONSOLIDATION_HOUR",
    "VOICE_STT_MODEL",
    "VOICE_TTS_MODEL",
    "VOICE_TTS_VOICE",
    "VOICE_AVATAR_FORMAT",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def tmp_vault(tmp_path: Path) -> Path:
    path = tmp_path / "vault"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def isolated_settings_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Hide the developer shell and repo-root .env; restore anything .env adds."""
    monkeypatch.chdir(tmp_path)
    for key in _SETTINGS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
