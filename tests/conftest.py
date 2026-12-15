import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from my_agents.agents.worker.sqlite import SQLiteJobStore
from my_agents.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer shell from changing settings-dependent test behavior."""
    for key in Settings.model_fields:
        monkeypatch.delenv(key.upper(), raising=False)
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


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


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SQLiteJobStore]:
    instance = SQLiteJobStore(tmp_path / "bus.db")
    await instance.start()
    yield instance
    await instance.close()
