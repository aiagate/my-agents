from collections.abc import Mapping
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import dotenv_values
from flow_res import Err, Ok, Result
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
)

from my_agents.core.types import (
    AppError,
    AppErrorKind,
    SecretStr,
)
from my_agents.shell.mcp import McpServerSpec, StdioMcpServer, parse_mcp_servers

DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEZONE = "Asia/Tokyo"


def _timezone(value: object) -> str:
    if value is None:
        return DEFAULT_TIMEZONE
    if not isinstance(value, str):
        raise ValueError("Timezone must be an IANA timezone name.")
    name = value.strip() or DEFAULT_TIMEZONE
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown IANA timezone: {name!r}") from exc
    return name


def _optional_path(value: object) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return Path(text).expanduser()
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc


def _data_dir(value: object) -> Path:
    return _optional_path(value) or _default_data_dir()


def _default_data_dir() -> Path:
    return Path.cwd() / "data"


def _blank_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _llm_base_url(value: object) -> str:
    return str(value or "").strip() or DEFAULT_LLM_BASE_URL


class Settings(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        populate_by_name=True,
        extra="ignore",
        alias_generator=str.upper,
    )

    llm_model: Annotated[str | None, BeforeValidator(_blank_to_none)] = None
    llm_base_url: Annotated[str, BeforeValidator(_llm_base_url)] = DEFAULT_LLM_BASE_URL
    llm_api_key: Annotated[SecretStr | None, BeforeValidator(_blank_to_none)] = None
    data_dir: Annotated[Path, BeforeValidator(_data_dir)] = Field(
        default_factory=_default_data_dir
    )
    mcp_servers_json: Annotated[SecretStr | None, BeforeValidator(_blank_to_none)] = (
        None
    )
    server_host: str = "127.0.0.1"
    server_port: Annotated[int, Field(ge=0, le=65535)] = 8080
    timezone: Annotated[str, BeforeValidator(_timezone)] = DEFAULT_TIMEZONE
    heartbeat_interval_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = (
        900.0
    )
    llm_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 60.0
    llm_max_retries: Annotated[int, Field(ge=0)] = 2
    log_path: Annotated[Path | None, BeforeValidator(_optional_path)] = None
    web_dist_dir: Annotated[Path | None, BeforeValidator(_optional_path)] = None
    vapid_private_key: Annotated[SecretStr | None, BeforeValidator(_blank_to_none)] = (
        None
    )
    vapid_subject: Annotated[str | None, BeforeValidator(_blank_to_none)] = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def tzinfo(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def mcp_servers(self) -> Result[tuple[McpServerSpec, ...], AppError]:
        raw = (
            None
            if self.mcp_servers_json is None
            else self.mcp_servers_json.get_secret_value()
        )
        return parse_mcp_servers(raw)


def _spec_secrets(spec: McpServerSpec) -> tuple[SecretStr, ...]:
    if isinstance(spec, StdioMcpServer):
        return tuple(value for _name, value in spec.env)
    return (spec.url, *(value for _name, value in spec.headers))


def static_secrets(settings: Settings) -> tuple[SecretStr, ...]:
    secrets: list[SecretStr] = []
    for secret in (
        settings.llm_api_key,
        settings.vapid_private_key,
    ):
        if secret is not None:
            secrets.append(secret)
    servers = settings.mcp_servers
    if not isinstance(servers, Err):
        for spec in servers.value:
            secrets.extend(_spec_secrets(spec))
    return tuple(secrets)


def load_settings(
    *,
    env: Mapping[str, str],
    env_path: Path | None = None,
) -> Result[Settings, AppError]:
    merged: dict[str, object] = {}
    if env_path is not None:
        try:
            merged.update(dotenv_values(env_path))
        except (OSError, UnicodeError) as exc:
            return Err(
                AppError(
                    AppErrorKind.VALIDATION,
                    f"Cannot read .env file: {exc}",
                )
            )
    merged.update(env)
    try:
        return Ok(Settings.model_validate(merged))
    except ValidationError as exc:
        messages = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "settings"
            messages.append(f"Invalid setting '{location}': {error['msg']}")
        return Err(AppError(AppErrorKind.VALIDATION, "; ".join(messages)))
