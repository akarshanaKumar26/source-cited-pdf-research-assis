"""Typed interface for deterministic text normalization."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import PageExtraction
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class TextNormalizer(Protocol):
    """Normalizes extracted PDF page text deterministically."""

    def normalize_page(self, page: PageExtraction) -> PageExtraction:
        """Return a PageExtraction with normalized_text populated."""
        ...


class UnimplementedTextNormalizer:
    """Phase 1 placeholder that fails explicitly until Phase 2 implementation."""

    def normalize_page(self, page: PageExtraction) -> PageExtraction:
        raise NotImplementedCapabilityError("text_normalization")
