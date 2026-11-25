"""Runtime settings, read from environment variables and an optional `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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
    cloud_timeout_seconds: float = 60.0
    local_timeout_seconds: float = 120.0
    host: str = "127.0.0.1"
    port: int = 8088


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
