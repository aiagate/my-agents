from pathlib import Path

import pytest

from my_agents.config import Settings, load_settings


def test_defaults() -> None:
    settings = load_settings(env={})

    assert settings.llm_base_url == ""
    assert settings.llm_model == ""
    assert settings.llm_timeout_sec == 300.0
    assert settings.workspace_path == Path("data/workspace")
    assert settings.obsidian_vault_path == Path.home() / ".my-agents" / "vault"
    assert settings.sandbox_mode == "gvisor"
    assert settings.docker_image == "python:3.13-slim"
    assert settings.dev_allow_insecure_host_origin is False
    assert settings.heartbeat_interval_sec == 1800
    assert settings.mcp_config_path is None
    assert settings.error_webhook_file is None
    assert settings.agent_profile_dir == "agents/default"
    assert settings.consolidation_l1_model == ""
    assert settings.consolidation_l2_model == ""
    assert load_settings(env={"HEARTBEAT_INTERVAL_SEC": "600"}).heartbeat_interval_sec == 600
    overridden = load_settings(
        env={
            "AGENT_PROFILE_DIR": "agents/work",
            "CONSOLIDATION_L1_MODEL": "small",
            "CONSOLIDATION_L2_MODEL": "large",
            "ERROR_WEBHOOK_FILE": "/tmp/error-webhook",
        }
    )
    assert overridden.agent_profile_dir == "agents/work"
    assert overridden.consolidation_l1_model == "small"
    assert overridden.consolidation_l2_model == "large"
    assert overridden.error_webhook_file == Path("/tmp/error-webhook")


def test_mcp_config_path_blank_is_none_and_nonblank_is_path() -> None:
    for blank in ("", "   ", "\t\n"):
        assert load_settings(env={"MCP_CONFIG_PATH": blank}).mcp_config_path is None
        assert Settings(mcp_config_path=blank).mcp_config_path is None
    assert load_settings(env={"MCP_CONFIG_PATH": "/tmp/mcp.json"}).mcp_config_path == Path("/tmp/mcp.json")


def test_sandbox_mode_and_image_overrides() -> None:
    for mode in ("gvisor", "apple_container", "local_dev"):
        assert load_settings(env={"SANDBOX_MODE": mode}).sandbox_mode == mode
    assert load_settings(env={"DOCKER_IMAGE": "python:3.12-slim"}).docker_image == "python:3.12-slim"

    with pytest.raises(ValueError):
        load_settings(env={"SANDBOX_MODE": "docker"})


def test_disposable_defaults_to_local_dev() -> None:
    settings = load_settings(env={"DEV_DISPOSABLE": "1"})

    assert settings.sandbox_mode == "local_dev"
    # An explicit mode still wins over the disposable default.
    assert load_settings(env={"DEV_DISPOSABLE": "1", "SANDBOX_MODE": "gvisor"}).sandbox_mode == "gvisor"
    assert Settings(dev_disposable=True).sandbox_mode == "local_dev"
    assert Settings(dev_disposable=True, sandbox_mode="gvisor").sandbox_mode == "gvisor"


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
