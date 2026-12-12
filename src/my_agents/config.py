"""Environment-backed application settings."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

type SandboxMode = Literal["gvisor", "apple_container", "local_dev"]
type AvatarFormat = str

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_sec: float = 120.0
    light_llm_model: str = ""
    obsidian_vault_path: Path = Path.home() / ".my-agents" / "vault"
    workspace_path: Path = Path("data/workspace")
    db_path: Path = Path("data/my_agents.db")
    host: str = "127.0.0.1"
    port: int = 8000
    sandbox_mode: SandboxMode = "gvisor"
    docker_image: str = "python:3.13-slim"
    mcp_webhook_secret: str = ""
    # Development escape hatches: each one relaxes exactly one guardrail.
    dev_allow_insecure_host_origin: bool = False
    dev_disposable: bool = False
    dev_no_external_accounts: bool = False
    dev_dummy_vault: bool = False
    max_context_tokens: int = 128_000
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    heartbeat_interval_sec: int = 300
    voice_stt_provider: str = "openai"
    voice_tts_provider: str = "openai"
    voice_stt_model: str = "whisper-1"
    voice_tts_model: str = "tts-1"
    voice_tts_voice: str = "alloy"
    voice_avatar_format: str = "vrm"
    voice_vad_threshold_rms: float = 500.0
    voice_vad_hangover_chunks: int = 2

    @property
    def effective_light_model(self) -> str:
        return self.light_llm_model or self.llm_model

    @model_validator(mode="after")
    def _disposable_defaults(self) -> "Settings":
        """A disposable dev machine runs on the host sandbox unless told otherwise."""
        if self.dev_disposable and "sandbox_mode" not in self.model_fields_set:
            self.sandbox_mode = "local_dev"
        return self

    @model_validator(mode="after")
    def _repo_vault_guard(self) -> "Settings":
        """Keep the memory vault out of the repository unless explicitly allowed."""
        if not self.dev_dummy_vault and _is_inside_repo(self.obsidian_vault_path):
            raise ValueError("obsidian_vault_path must point outside the repository unless DEV_DUMMY_VAULT is set")
        return self

    @property
    def cua_skip_confirmation(self) -> bool:
        """CUA confirmation may be skipped only on a disposable, offline sandbox."""
        return self.dev_disposable and self.dev_no_external_accounts


def _is_inside_repo(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    return resolved == _REPO_ROOT or resolved.is_relative_to(_REPO_ROOT)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    return Settings.model_validate({key: source[key.upper()] for key in Settings.model_fields if key.upper() in source})
