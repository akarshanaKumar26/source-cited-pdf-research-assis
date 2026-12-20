"""Typed interface for sparse lexical retrieval (BM25)."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import RetrievedEvidence
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class SparseRetriever(Protocol):
    """Retrieves top-k evidence using sparse BM25 scoring."""

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """Return ranked sparse retrieval hits."""
        ...


class UnimplementedSparseRetriever:
    """Phase 1 placeholder that fails explicitly until Phase 3 implementation."""

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        raise NotImplementedCapabilityError("sparse_retrieval")
