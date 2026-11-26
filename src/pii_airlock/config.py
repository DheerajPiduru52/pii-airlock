"""Runtime settings, read from environment variables and an optional `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    cloud_base_url: str = ""
    cloud_api_key: str = ""
    cloud_model: str = ""
    local_base_url: str = "http://localhost:11434/v1"
    local_model: str = "gemma4:e4b"
    vault_path: Path = Path("var/vault.db")
    vault_ttl_seconds: int = 86400
    audit_path: Path = Path("var/audit.jsonl")
    audit_hmac_key: str = ""
    policy_path: Path = Path("policy.yaml")
    # Which detectors the gateway runs. "rules+model" is the real thing. "rules" exists for CI
    # and the rules-only ablation (no GPU): names and other contextual values are then NOT
    # detected. "model" is the model-only ablation arm.
    detectors: Literal["rules", "model", "rules+model"] = "rules+model"
    # Local-model detector settings, chosen on the dev split (results/tuning_dev.json).
    # Thinking on had the best recall there (1.000 on contextual types, 0.944 on recent dates
    # of birth) at about 2.0 s per message. For speed over recall, set CONTEXTUAL_THINKING=
    # false and CONTEXTUAL_EXAMPLES=turns: about 0.55 s, recall 0.970 and 0.833.
    contextual_thinking: bool = True
    contextual_examples: Literal["turns", "inline"] = "inline"
    contextual_temperature: float = 0.0
    contextual_timeout_seconds: float = 60.0
    cloud_timeout_seconds: float = 60.0
    local_timeout_seconds: float = 120.0
    host: str = "127.0.0.1"
    port: int = 8088


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
