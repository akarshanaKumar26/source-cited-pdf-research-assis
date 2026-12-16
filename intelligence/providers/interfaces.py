"""Typed interface for configurable LLM model providers (Ollama, cloud providers)."""

from typing import Protocol, runtime_checkable

from intelligence.config.settings import ModelProviderConfig
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class LLMProvider(Protocol):
    """Abstract model provider interface independent of Ollama or cloud SDKs."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelProviderConfig,
        model_id: str | None = None,
    ) -> str:
        """Return raw structured model text output."""
        ...


class UnimplementedLLMProvider:
    """Phase 1 placeholder that fails explicitly until Phase 4 implementation."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelProviderConfig,
        model_id: str | None = None,
    ) -> str:
        raise NotImplementedCapabilityError("llm_provider")
