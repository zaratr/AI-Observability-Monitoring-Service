"""Application configuration using Pydantic settings."""
from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, PositiveInt, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

TenantID = Annotated[str, StringConstraints(max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")]
ModelName = Annotated[str, StringConstraints(max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")]


class Settings(BaseSettings):
    """Central application settings."""

    app_name: str = "AI Observability Service"
    database_url: str = "sqlite+aiosqlite:///./observability.db"
    llm_provider: Literal["dummy", "ollama", "openai"] = "dummy"
    llm_models: set[ModelName] = Field(default_factory=lambda: {"dummy-llm"})
    ollama_base_url: str = "http://localhost:11434"
    enable_privacy_masking: bool = True
    max_stored_chars_per_field: int = Field(500, gt=0, le=4096)
    drift_threshold: float = Field(0.75, ge=-1, le=1)
    enable_evals: bool = True
    otel_console: bool = False
    api_tokens: dict[str, TenantID] = Field(default_factory=dict, repr=False)
    metrics_token: SecretStr | None = None
    redis_url: str = Field("redis://localhost:6379/0", repr=False)
    rate_limit_per_minute: PositiveInt = 60
    tenant_rate_limits: dict[TenantID, PositiveInt] = Field(default_factory=dict)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
