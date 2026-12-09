"""Environment-backed settings. Invalid values return Err, never raise."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv

from my_agents.result import AppError, Err, Ok, Result

type SandboxMode = Literal["gvisor", "apple_container", "local_dev"]
type AvatarFormat = Literal["live2d", "vrm"]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_VAULT_PATH = Path.home() / ".my-agents" / "vault"


@dataclass(frozen=True, slots=True)
class Settings:
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    light_llm_model: str = ""
    obsidian_vault_path: Path = field(default_factory=lambda: _DEFAULT_VAULT_PATH)
    workspace_path: Path = field(
        default_factory=lambda: Path.cwd() / "data" / "workspace"
    )
    db_path: Path = field(default_factory=lambda: Path.cwd() / "data" / "my_agents.db")
    sandbox_mode: SandboxMode = "gvisor"
    docker_image: str = "python:3.13-slim"
    cua_docker_image: str = "my-agents-cua:latest"
    mcp_webhook_secret: str = ""
    max_context_tokens: int = 128000
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    # Legacy setting retained for CUA operations.
    max_bash_timeout_sec: int = 600
    heartbeat_interval_sec: int = 300
    consolidation_hour: int = 3
    voice_stt_model: str = "whisper-1"
    voice_tts_model: str = "tts-1"
    voice_tts_voice: str = "alloy"
    voice_avatar_format: AvatarFormat = "live2d"

    @property
    def effective_light_model(self) -> str:
        return self.light_llm_model or self.llm_model


def _text(env: Mapping[str, str], key: str, default: str = "") -> str:
    return env.get(key, "").strip() or default


def _path(env: Mapping[str, str], key: str, default: Path) -> Path:
    raw = _text(env, key)
    return Path(raw).expanduser() if raw else default


def _int(
    env: Mapping[str, str],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> Result[int, AppError]:
    raw = _text(env, key)
    if not raw:
        return Ok(default)
    try:
        value = int(raw)
    except ValueError:
        return Err(AppError("invalid_config", f"{key} must be an integer"))
    if (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        return Err(AppError("invalid_config", f"{key} is out of range"))
    return Ok(value)


def _float(
    env: Mapping[str, str], key: str, default: float, *, minimum: float = 0.0
) -> Result[float, AppError]:
    raw = _text(env, key)
    if not raw:
        return Ok(default)
    try:
        value = float(raw)
    except ValueError:
        return Err(AppError("invalid_config", f"{key} must be a number"))
    if value < minimum:
        return Err(AppError("invalid_config", f"{key} is out of range"))
    return Ok(value)


def load_settings(dotenv_path: Path | str | None = None) -> Result[Settings, AppError]:
    """Load settings from .env (without overriding) and the current environment."""
    load_dotenv(dotenv_path=dotenv_path, override=False)
    env = os.environ

    raw_mode = _text(env, "SANDBOX_MODE", "gvisor")
    if raw_mode not in ("gvisor", "apple_container", "local_dev"):
        return Err(
            AppError(
                "invalid_config",
                "SANDBOX_MODE must be gvisor, apple_container or local_dev",
            )
        )
    raw_avatar = _text(env, "VOICE_AVATAR_FORMAT", "live2d")
    if raw_avatar not in ("live2d", "vrm"):
        return Err(
            AppError("invalid_config", "VOICE_AVATAR_FORMAT must be live2d or vrm")
        )

    max_context_tokens = _int(env, "MAX_CONTEXT_TOKENS", 128000, minimum=1)
    if isinstance(max_context_tokens, Err):
        return max_context_tokens
    max_bash_timeout_sec = _int(env, "MAX_BASH_TIMEOUT_SEC", 600, minimum=1)
    if isinstance(max_bash_timeout_sec, Err):
        return max_bash_timeout_sec
    heartbeat_interval_sec = _int(env, "HEARTBEAT_INTERVAL_SEC", 300, minimum=1)
    if isinstance(heartbeat_interval_sec, Err):
        return heartbeat_interval_sec
    consolidation_hour = _int(env, "CONSOLIDATION_HOUR", 3, minimum=0, maximum=23)
    if isinstance(consolidation_hour, Err):
        return consolidation_hour
    input_cost_per_1m = _float(env, "INPUT_COST_PER_1M", 0.0)
    if isinstance(input_cost_per_1m, Err):
        return input_cost_per_1m
    output_cost_per_1m = _float(env, "OUTPUT_COST_PER_1M", 0.0)
    if isinstance(output_cost_per_1m, Err):
        return output_cost_per_1m

    llm_model = _text(env, "LLM_MODEL")
    obsidian_vault_path = _path(env, "OBSIDIAN_VAULT_PATH", _DEFAULT_VAULT_PATH)
    try:
        resolved_vault = obsidian_vault_path.resolve()
    except (OSError, RuntimeError):
        return Err(
            AppError("invalid_config", "OBSIDIAN_VAULT_PATH is not a valid path")
        )
    if resolved_vault == _REPO_ROOT or resolved_vault.is_relative_to(_REPO_ROOT):
        return Err(
            AppError(
                "invalid_config",
                "OBSIDIAN_VAULT_PATH must point outside the repository",
            )
        )

    return Ok(
        Settings(
            llm_base_url=_text(env, "LLM_BASE_URL"),
            llm_api_key=_text(env, "LLM_API_KEY"),
            llm_model=llm_model,
            light_llm_model=_text(env, "LIGHT_LLM_MODEL") or llm_model,
            obsidian_vault_path=obsidian_vault_path,
            workspace_path=_path(
                env, "WORKSPACE_PATH", Path.cwd() / "data" / "workspace"
            ),
            db_path=_path(env, "DB_PATH", Path.cwd() / "data" / "my_agents.db"),
            sandbox_mode=cast(SandboxMode, raw_mode),
            docker_image=_text(env, "DOCKER_IMAGE", "python:3.13-slim"),
            cua_docker_image=_text(env, "CUA_DOCKER_IMAGE", "my-agents-cua:latest"),
            mcp_webhook_secret=_text(env, "MCP_WEBHOOK_SECRET"),
            max_context_tokens=max_context_tokens.value,
            input_cost_per_1m=input_cost_per_1m.value,
            output_cost_per_1m=output_cost_per_1m.value,
            max_bash_timeout_sec=max_bash_timeout_sec.value,
            heartbeat_interval_sec=heartbeat_interval_sec.value,
            consolidation_hour=consolidation_hour.value,
            voice_stt_model=_text(env, "VOICE_STT_MODEL", "whisper-1"),
            voice_tts_model=_text(env, "VOICE_TTS_MODEL", "tts-1"),
            voice_tts_voice=_text(env, "VOICE_TTS_VOICE", "alloy"),
            voice_avatar_format=cast(AvatarFormat, raw_avatar),
        )
    )
