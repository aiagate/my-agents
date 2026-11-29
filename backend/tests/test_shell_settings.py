from datetime import tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from flow_res import Ok
from pydantic import ValidationError

from my_agents.core.types import (
    AppErrorKind,
    ContextBudget,
    ProactivePolicy,
    SecretStr,
)
from my_agents.shell.settings import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_TIMEZONE,
    Settings,
    load_settings,
)
from tests.helpers import assert_err


def _settings(**values: object) -> Settings:
    return Settings.model_validate(values)


def test_settings_defaults_expose_paths_and_budget_properties(tmp_path: Path) -> None:
    settings = _settings(DATA_DIR=tmp_path)

    assert settings.llm_model is None
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.llm_api_key is None
    assert settings.embedding_model is None
    assert settings.embedding_base_url is None
    assert settings.embedding_api_key is None
    assert settings.timezone == DEFAULT_TIMEZONE
    assert settings.event_max_concurrency == 4
    assert settings.llm_timeout_seconds == 60.0
    assert settings.llm_max_retries == 2
    assert settings.context_input_budget_tokens == 16000
    assert settings.compaction_trigger_tokens == 6000
    assert settings.recall_token_budget == 1500
    assert settings.core_memory_max_chars == 4096
    assert settings.db_path == tmp_path / "state.db"
    assert settings.memory_index_path == tmp_path / "memory_index.db"
    assert settings.memory_dir == tmp_path / "memory"
    assert settings.resolved_embedding_base_url == DEFAULT_LLM_BASE_URL
    assert settings.resolved_embedding_api_key is None
    assert settings.tzinfo == ZoneInfo("Asia/Tokyo")
    assert isinstance(settings.tzinfo, tzinfo)
    assert settings.context_budget == ContextBudget(16000, 6000, 1500, 4096)
    assert settings.proactive_policy == ProactivePolicy(
        5, 22, 7, 10, tz=ZoneInfo("Asia/Tokyo")
    )
    assert isinstance(settings.mcp_servers, Ok)
    assert settings.mcp_servers.value == ()
    assert settings.web_dist_dir is None
    assert settings.log_path is None
    assert settings.vapid_private_key is None
    assert settings.vapid_subject is None


def test_settings_loads_dotenv_then_environment_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=from-dotenv\n"
        "LLM_API_KEY=llm-secret-from-file\n"
        "EMBEDDING_MODEL=dotenv-embed\n"
        "PROACTIVE_DAILY_CAP=9\n",
        encoding="utf-8",
    )

    loaded = load_settings(
        env={
            "LLM_MODEL": "from-env",
            "LLM_BASE_URL": "https://llm.example/v1",
            "EMBEDDING_MODEL": "embed-env",
            "EMBEDDING_BASE_URL": "https://embed.example/v1/",
            "EMBEDDING_API_KEY": "embed-secret",
            "DATA_DIR": str(tmp_path / "app"),
            "TIMEZONE": "UTC",
            "CONTEXT_INPUT_BUDGET_TOKENS": "9000",
            "COMPACTION_TRIGGER_TOKENS": "4000",
            "RECALL_TOKEN_BUDGET": "900",
            "CORE_MEMORY_MAX_CHARS": "2048",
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
    assert settings.embedding_model == "embed-env"
    assert settings.embedding_base_url == "https://embed.example/v1/"
    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "embed-secret"
    assert settings.db_path == tmp_path / "app" / "state.db"
    assert settings.timezone == "UTC"
    assert settings.tzinfo.utcoffset(None) is not None
    assert settings.context_budget == ContextBudget(9000, 4000, 900, 2048)
    assert settings.proactive_daily_cap == 9
    assert isinstance(settings.mcp_servers, Ok)
    assert settings.mcp_servers.value[0].name == "s"


def test_settings_blank_values_fall_back_and_resolved_secrets_prefer_embedding(
    tmp_path: Path,
) -> None:
    settings = _settings(
        DATA_DIR=tmp_path,
        LLM_BASE_URL="   ",
        LLM_API_KEY="llm-key",
        EMBEDDING_BASE_URL=" ",
        EMBEDDING_API_KEY=" ",
        TIMEZONE="Europe/Berlin",
        LOG_PATH=" ",
        WEB_DIST_DIR=" ",
    )

    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.embedding_base_url is None
    assert settings.embedding_api_key is None
    assert settings.resolved_embedding_base_url == DEFAULT_LLM_BASE_URL
    resolved = settings.resolved_embedding_api_key
    assert isinstance(resolved, SecretStr)
    assert resolved.get_secret_value() == "llm-key"
    assert settings.log_path is None
    assert settings.web_dist_dir is None
    assert settings.tzinfo == ZoneInfo("Europe/Berlin")

    overridden = _settings(
        DATA_DIR=tmp_path,
        LLM_API_KEY="llm-key",
        EMBEDDING_API_KEY="embed-key",
        EMBEDDING_BASE_URL="https://embed.example/v1",
        LLM_BASE_URL="https://llm.example/v1",
    )
    assert overridden.resolved_embedding_base_url == "https://embed.example/v1"
    resolved_override = overridden.resolved_embedding_api_key
    assert isinstance(resolved_override, SecretStr)
    assert resolved_override.get_secret_value() == "embed-key"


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


def test_settings_event_max_concurrency_is_positive_and_parsed() -> None:
    concurrency = load_settings(env={"EVENT_MAX_CONCURRENCY": "8"})
    assert isinstance(concurrency, Ok)
    assert concurrency.value.event_max_concurrency == 8
    assert_err(
        load_settings(env={"EVENT_MAX_CONCURRENCY": "0"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="EVENT_MAX_CONCURRENCY",
    )
    assert_err(
        load_settings(env={"EVENT_MAX_CONCURRENCY": "-1"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="EVENT_MAX_CONCURRENCY",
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


def test_settings_budget_relations_and_positive_bounds_are_validated() -> None:
    with pytest.raises(
        ValidationError, match="COMPACTION_TRIGGER_TOKENS must be less than"
    ):
        _settings(CONTEXT_INPUT_BUDGET_TOKENS=100, COMPACTION_TRIGGER_TOKENS=100)
    with pytest.raises(ValidationError, match="RECALL_TOKEN_BUDGET must be less than"):
        _settings(
            CONTEXT_INPUT_BUDGET_TOKENS=100,
            COMPACTION_TRIGGER_TOKENS=50,
            RECALL_TOKEN_BUDGET=100,
        )
    with pytest.raises(
        ValidationError, match="COMPACTION_TRIGGER_TOKENS must be less than"
    ):
        _settings(CONTEXT_INPUT_BUDGET_TOKENS=100, COMPACTION_TRIGGER_TOKENS=200)

    error = assert_err(
        load_settings(env={"CONTEXT_INPUT_BUDGET_TOKENS": "0"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'CONTEXT_INPUT_BUDGET_TOKENS'",
    )
    assert "greater than 0" in error.message
    assert_err(
        load_settings(env={"RECALL_TOKEN_BUDGET": "-1"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'RECALL_TOKEN_BUDGET'",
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
                "CONTEXT_INPUT_BUDGET_TOKENS": "0",
            }
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'SERVER_PORT'",
    )
    assert "Invalid setting 'CONTEXT_INPUT_BUDGET_TOKENS'" in error.message
    assert "; " in error.message

    scoped = assert_err(
        load_settings(env={"COMPACTION_TRIGGER_TOKENS": "20000"}),
        kind=AppErrorKind.VALIDATION,
        message_contains="Invalid setting 'settings'",
    )
    assert "COMPACTION_TRIGGER_TOKENS must be less than" in scoped.message
