"""Typed interface for page-aware and tokenizer-aware chunking."""

from typing import Protocol, runtime_checkable

from intelligence.config.settings import ChunkingConfig
from intelligence.pipeline.contracts import PageExtraction, TextChunk
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class PageAwareChunker(Protocol):
    """Splits normalized pages into deterministic TextChunk records."""

    def chunk_pages(
        self,
        pages: list[PageExtraction],
        config: ChunkingConfig,
    ) -> list[TextChunk]:
        """Chunk pages without crossing page boundaries unless configured."""
        ...


class UnimplementedPageAwareChunker:
    """Phase 1 placeholder that fails explicitly until Phase 2 implementation."""

    def chunk_pages(
        self,
        pages: list[PageExtraction],
        config: ChunkingConfig,
    ) -> list[TextChunk]:
        raise NotImplementedCapabilityError("page_aware_chunking")
