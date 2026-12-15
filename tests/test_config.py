from pathlib import Path

import pytest

from my_agents.config import Settings, load_settings


def test_defaults() -> None:
    settings = load_settings(env={})

    assert settings.llm_base_url == ""
    assert settings.llm_model == ""
    assert settings.workspace_path == Path("data/workspace")
    assert settings.obsidian_vault_path == Path.home() / ".my-agents" / "vault"
    assert settings.sandbox_mode == "gvisor"
    assert settings.docker_image == "python:3.13-slim"
    assert settings.cua_skip_confirmation is False
    assert settings.dev_allow_insecure_host_origin is False
    assert settings.heartbeat_interval_sec == 1800
    assert load_settings(env={"HEARTBEAT_INTERVAL_SEC": "600"}).heartbeat_interval_sec == 600


def test_sandbox_mode_and_image_overrides() -> None:
    for mode in ("gvisor", "apple_container", "local_dev"):
        assert load_settings(env={"SANDBOX_MODE": mode}).sandbox_mode == mode
    assert load_settings(env={"DOCKER_IMAGE": "python:3.12-slim"}).docker_image == "python:3.12-slim"

    with pytest.raises(ValueError):
        load_settings(env={"SANDBOX_MODE": "docker"})


def test_disposable_defaults_to_local_dev_without_external_accounts() -> None:
    settings = load_settings(env={"DEV_DISPOSABLE": "1"})

    assert settings.sandbox_mode == "local_dev"
    assert settings.dev_no_external_accounts is False
    # Disposable alone is not enough to skip CUA confirmation.
    assert settings.cua_skip_confirmation is False
    # An explicit mode still wins over the disposable default.
    assert load_settings(env={"DEV_DISPOSABLE": "1", "SANDBOX_MODE": "gvisor"}).sandbox_mode == "gvisor"
    assert Settings(dev_disposable=True).sandbox_mode == "local_dev"
    assert Settings(dev_disposable=True, sandbox_mode="gvisor").sandbox_mode == "gvisor"


def test_cua_skip_confirmation_needs_both_dev_flags() -> None:
    assert load_settings(env={"DEV_NO_EXTERNAL_ACCOUNTS": "1"}).cua_skip_confirmation is False
    settings = load_settings(env={"DEV_DISPOSABLE": "1", "DEV_NO_EXTERNAL_ACCOUNTS": "true"})

    assert settings.cua_skip_confirmation is True


def test_repo_vault_requires_dummy_vault_flag() -> None:
    inside = Path(__file__).resolve().parents[1] / "data" / "vault"

    with pytest.raises(ValueError):
        load_settings(env={"OBSIDIAN_VAULT_PATH": str(inside)})
    assert load_settings(env={"OBSIDIAN_VAULT_PATH": str(inside), "DEV_DUMMY_VAULT": "1"}).obsidian_vault_path == inside

    # The guard is enforced by the model itself, not just load_settings.
    with pytest.raises(ValueError):
        Settings(obsidian_vault_path=inside)
    assert Settings(obsidian_vault_path=inside, dev_dummy_vault=True).obsidian_vault_path == inside
    assert Settings().obsidian_vault_path == Path.home() / ".my-agents" / "vault"


def test_env_overrides_and_coercion() -> None:
    settings = load_settings(
        env={
            "LLM_BASE_URL": "http://llm.local/v1",
            "LLM_MODEL": "big",
            "LIGHT_LLM_MODEL": "small",
            "WORKSPACE_PATH": "/tmp/ws",
            "PORT": "9000",
            "DEV_ALLOW_INSECURE_HOST_ORIGIN": "true",
        }
    )

    assert settings.llm_base_url == "http://llm.local/v1"
    assert settings.llm_model == "big"
    assert settings.workspace_path == Path("/tmp/ws")
    assert settings.port == 9000
    assert settings.dev_allow_insecure_host_origin is True


def test_arbitrary_paths_are_allowed(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    settings = load_settings(
        env={
            "WORKSPACE_PATH": str(workspace),
            "OBSIDIAN_VAULT_PATH": str(workspace / "vault"),
        }
    )
    assert settings.workspace_path == workspace
    assert settings.obsidian_vault_path == workspace / "vault"

    # Repository-relative and parent paths are not rejected either.
    assert load_settings(env={"WORKSPACE_PATH": "data/workspace"}).workspace_path == Path("data/workspace")
    nested = load_settings(env={"WORKSPACE_PATH": str(workspace / "a" / "b")})
    assert nested.workspace_path.parent.parent == workspace


def test_effective_light_model() -> None:
    assert load_settings(env={"LLM_MODEL": "big"}).effective_light_model == "big"
    assert load_settings(env={"LLM_MODEL": "big", "LIGHT_LLM_MODEL": "small"}).effective_light_model == "small"
