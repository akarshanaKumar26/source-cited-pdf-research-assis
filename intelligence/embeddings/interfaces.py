"""Typed interface for embedding generation."""

from typing import Protocol, runtime_checkable

from intelligence.config.settings import EmbeddingConfig
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Generates dense vector embeddings for text chunks and queries."""

    def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
        """Return normalized embedding vectors matching len(texts)."""
        ...


class UnimplementedEmbeddingProvider:
    """Phase 1 placeholder that fails explicitly until Phase 3 implementation."""

    def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
        raise NotImplementedCapabilityError("embeddings")
