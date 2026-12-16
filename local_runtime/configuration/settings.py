"""Local companion runtime configuration for local_private execution."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class LocalRuntimeSettings(BaseSettings):
    """Settings for the on-device local companion service."""

    host: str = "127.0.0.1"
    port: int = 8000
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    local_storage_dir: str = "./local_data/storage"
    local_sqlite_path: str = "./local_data/metadata.db"
    require_loopback_bind: bool = True

    model_config = SettingsConfigDict(
        env_prefix="LOCAL_RUNTIME_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def origin_list(self) -> list[str]:
        """Return allowed browser origins for local companion requests."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
