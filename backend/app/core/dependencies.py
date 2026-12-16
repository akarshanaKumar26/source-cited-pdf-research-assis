"""Application dependency injection providers."""

from typing import Annotated

from fastapi import Depends

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import ProviderUnavailableError
from backend.app.services.intelligence_boundary import (
    IntelligenceAdapter,
    UnconfiguredIntelligenceAdapter,
)
from backend.app.services.test_intelligence_adapter import DeterministicTestIntelligenceAdapter


def get_app_settings() -> Settings:
    """Provide application settings."""
    return get_settings()


def get_intelligence_adapter(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> IntelligenceAdapter:
    """Resolve the active intelligence adapter without silent production mocking."""
    mode = settings.intelligence_provider_mode
    if mode == "deterministic_test":
        if settings.app_env.lower() == "production":
            raise ProviderUnavailableError(
                "Test intelligence adapter is forbidden in production.",
                retryable=False,
            )
        return DeterministicTestIntelligenceAdapter()
    if mode == "intelligence_package":
        raise ProviderUnavailableError(
            "Shared intelligence package integration is not yet wired in Phase 1.",
            retryable=False,
        )
    return UnconfiguredIntelligenceAdapter()
