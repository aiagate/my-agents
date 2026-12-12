"""Environment-backed application settings."""

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

type AvatarFormat = str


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
    max_context_tokens: int = 128_000
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    heartbeat_interval_sec: int = 300
    cua_auto_approve: bool = True
    cua_timeout_sec: int = 600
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


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    return Settings.model_validate({key: source[key.upper()] for key in Settings.model_fields if key.upper() in source})
