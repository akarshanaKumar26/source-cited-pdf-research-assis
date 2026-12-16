"""Typed interface for Reciprocal Rank Fusion (RRF) hybrid retrieval."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import RetrievedEvidence
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class HybridFusionRetriever(Protocol):
    """Combines dense and sparse retrieval lists using Reciprocal Rank Fusion."""

    def fuse(
        self,
        query_id: str,
        dense_hits: list[RetrievedEvidence],
        sparse_hits: list[RetrievedEvidence],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[RetrievedEvidence]:
        """Return fused and re-ranked RetrievedEvidence items."""
        ...


class UnimplementedHybridFusionRetriever:
    """Phase 1 placeholder that fails explicitly until Phase 3 implementation."""

    def fuse(
        self,
        query_id: str,
        dense_hits: list[RetrievedEvidence],
        sparse_hits: list[RetrievedEvidence],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[RetrievedEvidence]:
        raise NotImplementedCapabilityError("hybrid_fusion_retrieval")
