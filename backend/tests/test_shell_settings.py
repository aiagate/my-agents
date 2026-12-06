from datetime import tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from flow_res import Ok
from pydantic import ValidationError

from my_agents.core.types import (
    AppErrorKind,
)
from my_agents.shell.settings import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_TIMEZONE,
    Settings,
    load_settings,
    static_secrets,
)
from tests.helpers import assert_err


def _settings(**values: object) -> Settings:
    return Settings.model_validate(values)


def test_settings_defaults_expose_runtime_settings_and_paths(tmp_path: Path) -> None:
    settings = _settings(DATA_DIR=tmp_path)

    assert settings.llm_model is None
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.llm_api_key is None
    assert settings.timezone == DEFAULT_TIMEZONE
    assert settings.heartbeat_interval_seconds == 900.0
    assert settings.llm_timeout_seconds == 60.0
    assert settings.llm_max_retries == 2
    assert settings.db_path == tmp_path / "state.db"
    assert settings.memory_dir == tmp_path / "memory"
    assert settings.tzinfo == ZoneInfo("Asia/Tokyo")
    assert isinstance(settings.tzinfo, tzinfo)
    assert isinstance(settings.mcp_servers, Ok)
    assert settings.mcp_servers.value == ()
    assert settings.web_dist_dir is None
    assert settings.log_path is None
    assert settings.vapid_private_key is None
    assert settings.vapid_subject is None


def test_settings_loads_dotenv_then_environment_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=from-dotenv\nLLM_API_KEY=llm-secret-from-file\n",
        encoding="utf-8",
    )

    loaded = load_settings(
        env={
            "LLM_MODEL": "from-env",
            "LLM_BASE_URL": "https://llm.example/v1",
            "DATA_DIR": str(tmp_path / "app"),
            "TIMEZONE": "UTC",
            "MCP_SERVERS_JSON": '{"s":{"command":"python"}}',
        },
        env_path=env_file,
    )

    assert isinstance(loaded, Ok)
    settings = loaded.value
    assert settings.llm_model == "from-env"
    assert settings.llm_base_url == "https://llm.example/v1"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "llm-secret-from-file"
    assert settings.db_path == tmp_path / "app" / "state.db"
    assert settings.timezone == "UTC"
    assert settings.tzinfo.utcoffset(None) is not None
    assert isinstance(settings.mcp_servers, Ok)
    assert settings.mcp_servers.value[0].name == "s"


def test_settings_timezone_defaults_and_rejects_unknown_values() -> None:
    assert _settings(TIMEZONE="  ").timezone == DEFAULT_TIMEZONE
    assert _settings(TIMEZONE=None).timezone == DEFAULT_TIMEZONE
    assert _settings(TIMEZONE="Asia/Tokyo").tzinfo == ZoneInfo("Asia/Tokyo")

    with pytest.raises(ValidationError, match="Unknown IANA timezone"):
        _settings(TIMEZONE="Mars/Olympus")
    with pytest.raises(ValidationError, match="Timezone must be an IANA timezone name"):
        _settings(TIMEZONE=123)

    error = assert_err(
        load_settings(env={"TIMEZONE": "Nowhere/Land"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'TIMEZONE'",
    )
    assert "Unknown IANA timezone" in error.message


def test_settings_parses_positive_heartbeat_intervals() -> None:
    loaded = load_settings(env={"HEARTBEAT_INTERVAL_SECONDS": "7.5"})
    assert isinstance(loaded, Ok)
    assert loaded.value.heartbeat_interval_seconds == 7.5
    for invalid in ("0", "-1", "nan", "inf", "bad"):
        assert_err(
            load_settings(env={"HEARTBEAT_INTERVAL_SECONDS": invalid}),
            kind=AppErrorKind.VALIDATION,
            message_contains="HEARTBEAT_INTERVAL_SECONDS",
        )


def test_settings_llm_timeout_and_retries_validation() -> None:
    custom = load_settings(env={"LLM_TIMEOUT_SECONDS": "12.5", "LLM_MAX_RETRIES": "0"})
    assert isinstance(custom, Ok)
    assert (custom.value.llm_timeout_seconds, custom.value.llm_max_retries) == (12.5, 0)

    higher = load_settings(env={"LLM_TIMEOUT_SECONDS": "5", "LLM_MAX_RETRIES": "4"})
    assert isinstance(higher, Ok)
    assert (higher.value.llm_timeout_seconds, higher.value.llm_max_retries) == (5.0, 4)

    for bad_timeout in ("0", "-1.5", "nan", "inf", "bad"):
        assert_err(
            load_settings(env={"LLM_TIMEOUT_SECONDS": bad_timeout}),
            kind=AppErrorKind.VALIDATION,
            message_contains="LLM_TIMEOUT_SECONDS",
        )

    for bad_retries in ("-1", "bad"):
        assert_err(
            load_settings(env={"LLM_MAX_RETRIES": bad_retries}),
            kind=AppErrorKind.VALIDATION,
            message_contains="LLM_MAX_RETRIES",
        )


def test_settings_resolves_optional_paths_and_rejects_broken_home(
    tmp_path: Path,
) -> None:
    settings = _settings(
        DATA_DIR=tmp_path,
        LOG_PATH=str(tmp_path / "logs" / "app.jsonl"),
        WEB_DIST_DIR="~/web-dist",
    )

    assert settings.log_path == tmp_path / "logs" / "app.jsonl"
    assert settings.web_dist_dir == Path.home() / "web-dist"
    assert _settings(DATA_DIR=tmp_path, WEB_DIST_DIR=None).web_dist_dir is None

    assert_err(
        load_settings(env={"LOG_PATH": "~nonexistent_user_zzz/log.jsonl"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Could not determine home directory",
    )


def test_settings_default_data_dir_blank_data_dir_and_web_vapid_fields(
    tmp_path: Path,
) -> None:
    defaulted = _settings()
    assert defaulted.data_dir == Path.cwd() / "data"
    assert _settings(DATA_DIR="").data_dir == Path.cwd() / "data"
    assert _settings(DATA_DIR=tmp_path).data_dir == tmp_path

    configured = _settings(
        VAPID_PRIVATE_KEY="private-material",
        VAPID_SUBJECT="mailto:ops@example.com",
        WEB_DIST_DIR=str(tmp_path / "dist"),
    )
    assert configured.vapid_private_key is not None
    assert configured.vapid_private_key.get_secret_value() == "private-material"
    assert "private-material" not in repr(configured.vapid_private_key)
    assert configured.vapid_subject == "mailto:ops@example.com"
    assert configured.web_dist_dir == tmp_path / "dist"

    blank = _settings(
        VAPID_PRIVATE_KEY=" ",
        VAPID_SUBJECT=" ",
        MCP_SERVERS_JSON=" ",
    )
    assert blank.vapid_private_key is None
    assert blank.vapid_subject is None
    assert isinstance(blank.mcp_servers, Ok)
    assert blank.mcp_servers.value == ()


def test_load_settings_rejects_unreadable_env_files(tmp_path: Path) -> None:
    bad_env = tmp_path / ".env"
    bad_env.write_bytes(b"\xff")

    assert_err(
        load_settings(env={}, env_path=bad_env),
        kind=AppErrorKind.VALIDATION,
        message_contains="Cannot read .env file",
    )


def test_load_settings_reports_every_invalid_field_and_settings_scope() -> None:
    error = assert_err(
        load_settings(
            env={
                "SERVER_PORT": "not-an-int",
                "HEARTBEAT_INTERVAL_SECONDS": "0",
            }
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'SERVER_PORT'",
    )
    assert "Invalid setting 'HEARTBEAT_INTERVAL_SECONDS'" in error.message
    assert "; " in error.message


def test_secrets_include_mcp_and_runtime_credentials() -> None:
    settings = Settings.model_validate(
        {
            "LLM_API_KEY": "llm",
            "VAPID_PRIVATE_KEY": "push",
            "MCP_SERVERS_JSON": '{"stdio":{"command":"server","env":{"TOKEN":"stdio"}},"remote":{"url":"https://example.test/mcp","headers":{"Authorization":"remote"}}}',
        }
    )
    assert {item.get_secret_value() for item in static_secrets(settings)} == {
        "llm",
        "push",
        "stdio",
        "remote",
        "https://example.test/mcp",
    }
