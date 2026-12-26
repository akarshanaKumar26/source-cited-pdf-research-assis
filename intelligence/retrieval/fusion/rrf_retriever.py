"""Reciprocal Rank Fusion (RRF) hybrid retrieval combining dense and sparse channels."""

from __future__ import annotations

from dataclasses import dataclass

from intelligence.config.settings import RetrievalConfig
from intelligence.pipeline.contracts import EvidenceReference, RetrievedEvidence
from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
from intelligence.retrieval.sparse.bm25_retriever import BM25SparseRetriever


@dataclass
class _FusionAccumulator:
    evidence: EvidenceReference
    rrf_score: float = 0.0
    best_channel_rank: int = 10**9
    dense_rank: int | None = None
    sparse_rank: int | None = None


class RRFHybridRetriever:
    """Combines dense (FAISS) and sparse (BM25) retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: FaissDenseRetriever | None = None,
        sparse_retriever: BM25SparseRetriever | None = None,
        retrieval_config: RetrievalConfig | None = None,
        *,
        dense_candidate_k: int = 20,
        sparse_candidate_k: int = 20,
    ) -> None:
        if dense_candidate_k < 1 or sparse_candidate_k < 1:
            raise ContractValidationError("Candidate depths must be >= 1")
        self._dense_retriever = dense_retriever
        self._sparse_retriever = sparse_retriever
        self._retrieval_config = retrieval_config or RetrievalConfig(
            retrieval_config_id="hybrid_rrf_top5_v1",
            method="hybrid_rrf",
            top_k=5,
            rrf_k=60,
        )
        self._dense_candidate_k = dense_candidate_k
        self._sparse_candidate_k = sparse_candidate_k

    def fuse(
        self,
        query_id: str,
        dense_hits: list[RetrievedEvidence],
        sparse_hits: list[RetrievedEvidence],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[RetrievedEvidence]:
        """Fuse dense and sparse rankings using RRF(d) = sum(1 / (rrf_k + rank_i(d)))."""
        if not query_id or not query_id.strip():
            raise ContractValidationError("query_id must be a non-empty string")
        if top_k < 1:
            raise ContractValidationError("top_k must be >= 1")
        if rrf_k < 1:
            raise ContractValidationError("rrf_k must be >= 1")

        accumulators: dict[str, _FusionAccumulator] = {}

        def _accumulate(hits: list[RetrievedEvidence], channel: str) -> None:
            seen_in_channel: set[str] = set()
            for hit in hits:
                if hit.query_id != query_id:
                    raise ContractValidationError(
                        f"Mismatched query_id in {channel} hit: {hit.query_id} != {query_id}"
                    )
                if hit.rank < 1:
                    raise ContractValidationError(f"1-based rank required, got {hit.rank}")
                chunk_id = hit.evidence.chunk_id
                if chunk_id in seen_in_channel:
                    continue
                seen_in_channel.add(chunk_id)

                acc = accumulators.get(chunk_id)
                if acc is None:
                    acc = _FusionAccumulator(evidence=hit.evidence)
                    accumulators[chunk_id] = acc
                else:
                    if (
                        acc.evidence.document_id != hit.evidence.document_id
                        or acc.evidence.document_version != hit.evidence.document_version
                        or acc.evidence.page_number != hit.evidence.page_number
                        or acc.evidence.original_text != hit.evidence.original_text
                    ):
                        raise ContractValidationError(
                            f"Inconsistent evidence metadata across channels for chunk {chunk_id}"
                        )

                acc.rrf_score += 1.0 / (rrf_k + hit.rank)
                acc.best_channel_rank = min(acc.best_channel_rank, hit.rank)
                if channel == "dense":
                    acc.dense_rank = hit.rank
                else:
                    acc.sparse_rank = hit.rank

        _accumulate(dense_hits, "dense")
        _accumulate(sparse_hits, "sparse")

        ranked = sorted(
            accumulators.values(),
            key=lambda acc: (
                -acc.rrf_score,
                acc.best_channel_rank,
                acc.evidence.document_id,
                acc.evidence.document_version,
                acc.evidence.page_number,
                acc.evidence.chunk_id,
            ),
        )[:top_k]

        return [
            RetrievedEvidence(
                query_id=query_id,
                retrieval_config_id=self._retrieval_config.retrieval_config_id,
                evidence=acc.evidence,
                retrieval_method="hybrid_rrf",
                score=acc.rrf_score,
                score_semantics="rrf_rank_fusion_higher_is_better",
                rank=rank_idx,
            )
            for rank_idx, acc in enumerate(ranked, start=1)
        ]

    def retrieve_authorized(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope | None,
        requested_document_ids: list[str] | None = None,
        *,
        dense_candidate_k: int | None = None,
        sparse_candidate_k: int | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedEvidence]:
        """Run dense and sparse retrieval under the same scope and fuse with RRF."""
        if self._dense_retriever is None or self._sparse_retriever is None:
            raise ContractValidationError(
                "Both dense_retriever and sparse_retriever are required for retrieve_authorized()"
            )
        if not query_id or not query_id.strip():
            raise ContractValidationError("query_id must be a non-empty string")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ContractValidationError("query_text must be a non-empty string")
        if top_k < 1:
            raise ContractValidationError("top_k must be >= 1")
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope (fail-closed)."
            )

        if not authorization_scope.narrow_document_ids(requested_document_ids):
            return []

        eff_dense_k = max(top_k, dense_candidate_k or self._dense_candidate_k)
        eff_sparse_k = max(top_k, sparse_candidate_k or self._sparse_candidate_k)
        eff_rrf_k = rrf_k if rrf_k is not None else (self._retrieval_config.rrf_k or 60)

        # Fail explicitly if either provider fails; never silently degrade.
        dense_hits = self._dense_retriever.retrieve_authorized(
            query_id=query_id,
            query_text=query_text,
            top_k=eff_dense_k,
            authorization_scope=authorization_scope,
            requested_document_ids=requested_document_ids,
        )
        sparse_hits = self._sparse_retriever.retrieve_authorized(
            query_id=query_id,
            query_text=query_text,
            top_k=eff_sparse_k,
            authorization_scope=authorization_scope,
            requested_document_ids=requested_document_ids,
        )
        return self.fuse(
            query_id=query_id,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            top_k=top_k,
            rrf_k=eff_rrf_k,
        )
