"""Environment-based application settings for the backend service."""

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

IntelligenceProviderMode = Literal[
    "disabled",
    "deterministic_test",
    "intelligence_package",
]
RuntimeMode = Literal["local_private", "cloud_synced"]


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "Source-Cited PDF Research Assistant"
    app_env: str = "development"
    app_phase: str = "Phase 2-D-2: Workspace Conversations, PDF Viewer & Local-Private APIs"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    default_privacy_mode: RuntimeMode = "local_private"
    runtime_mode: RuntimeMode = "local_private"
    local_runtime_url: str = "http://127.0.0.1:8000"
    cloud_api_base_url: str | None = None

    local_storage_dir: str = "./local_data/storage"
    local_sqlite_path: str = "./local_data/metadata.db"
    local_session_ttl_seconds: int = 3600
    max_upload_size_bytes: int = 25 * 1024 * 1024

    intelligence_provider_mode: IntelligenceProviderMode = "disabled"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_safety_boundaries(self) -> "Settings":
        """Prevent mock intelligence adapters from being enabled in production."""
        if (
            self.app_env.lower() == "production"
            and self.intelligence_provider_mode == "deterministic_test"
        ):
            raise ValueError(
                "deterministic_test intelligence provider cannot be enabled in production."
            )
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
