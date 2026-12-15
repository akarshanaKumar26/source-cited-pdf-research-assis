"""Typed interface for dense vector retrieval (FAISS / pgvector)."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import RetrievedEvidence
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class DenseRetriever(Protocol):
    """Retrieves top-k evidence using dense vector similarity."""

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """Return ranked dense retrieval hits."""
        ...


class UnimplementedDenseRetriever:
    """Phase 1 placeholder that fails explicitly until Phase 3 implementation."""

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        raise NotImplementedCapabilityError("dense_retrieval")
