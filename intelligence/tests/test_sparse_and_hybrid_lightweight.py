"""Lightweight unit tests for BM25 tokenization, sparse validation, and RRF fusion."""

import pytest

from intelligence.citations.evidence_ids import build_evidence_reference
from intelligence.pipeline.contracts import RetrievedEvidence, TextChunk
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    ProviderUnavailableError,
)
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.fusion import RRFHybridRetriever
from intelligence.retrieval.sparse import BM25SparseRetriever, BM25SparseStore, tokenize_for_bm25


def _make_chunk(
    *,
    document_id: str = "doc_1",
    document_version: int = 1,
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Sample chunk text.",
) -> TextChunk:
    return TextChunk(
        chunk_id=f"{document_id}:v{document_version}:p{page_number}:c{chunk_index}",
        document_id=document_id,
        document_version=document_version,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=4,
        tokenizer_id="test_tok",
        chunking_config_id="test_cfg",
    )


def _make_hit(
    *,
    query_id: str,
    chunk: TextChunk,
    rank: int,
    method: str,
    score: float,
) -> RetrievedEvidence:
    semantics = (
        "cosine_similarity_higher_is_better"
        if method == "dense"
        else "bm25_unbounded_higher_is_better"
    )
    return RetrievedEvidence(
        query_id=query_id,
        retrieval_config_id=f"{method}_cfg",
        evidence=build_evidence_reference(query_id, chunk),
        retrieval_method=method,  # type: ignore[arg-type]
        score=score,
        score_semantics=semantics,  # type: ignore[arg-type]
        rank=rank,
    )


def test_bm25_tokenizer_handles_unicode_numbers_and_identifiers() -> None:
    tokens = tokenize_for_bm25("Protocol ISO-9001:2015 achieved 99.4% accuracy on α-helix!")
    assert tokens == ["protocol", "iso", "9001", "2015", "achieved", "99", "4", "accuracy", "on", "α", "helix"]
    assert tokenize_for_bm25("   --- !!!   ") == []


def test_sparse_store_atomic_duplicate_rejection_and_retriever_fail_closed() -> None:
    store = BM25SparseStore()
    c1 = _make_chunk(document_id="doc_1", chunk_index=0, text="First chunk")
    assert store.add_chunks("ws_1", [c1]) == 1
    assert store.add_chunks("ws_1", []) == 0

    c2 = _make_chunk(document_id="doc_1", chunk_index=1, text="Second chunk")
    with pytest.raises(ContractValidationError, match="Duplicate chunk_id"):
        store.add_chunks("ws_1", [c2, c1])
    assert store.count == 1

    retriever = BM25SparseRetriever(sparse_store=store)
    with pytest.raises(InvalidEvidenceReferenceError, match="authorization scope"):
        retriever.retrieve("q_1", "First chunk", top_k=3)
    with pytest.raises(InvalidEvidenceReferenceError, match="authorization scope"):
        retriever.retrieve_authorized("q_1", "First chunk", top_k=3, authorization_scope=None)

    empty_scope = RetrievalAuthorizationScope(workspace_id="ws_1", authorized_document_ids=frozenset())
    assert retriever.retrieve_authorized("q_1", "First chunk", top_k=3, authorization_scope=empty_scope) == []


def test_rrf_fusion_math_dedup_single_channel_and_ties() -> None:
    fusion = RRFHybridRetriever()
    c_both = _make_chunk(document_id="doc_a", chunk_index=0, text="Both channels hit this")
    c_dense_only = _make_chunk(document_id="doc_b", chunk_index=0, text="Dense only hit")
    c_sparse_only = _make_chunk(document_id="doc_c", chunk_index=0, text="Sparse only hit")

    dense_hits = [
        _make_hit(query_id="q_1", chunk=c_dense_only, rank=1, method="dense", score=0.92),
        _make_hit(query_id="q_1", chunk=c_both, rank=2, method="dense", score=0.81),
    ]
    sparse_hits = [
        _make_hit(query_id="q_1", chunk=c_both, rank=1, method="sparse", score=12.4),
        _make_hit(query_id="q_1", chunk=c_sparse_only, rank=2, method="sparse", score=8.1),
    ]

    fused = fusion.fuse("q_1", dense_hits, sparse_hits, top_k=5, rrf_k=60)
    assert [h.evidence.chunk_id for h in fused] == [
        c_both.chunk_id,
        c_dense_only.chunk_id,
        c_sparse_only.chunk_id,
    ]
    assert fused[0].score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    # c_dense_only (rank 1 in dense) and c_sparse_only (rank 2 in sparse) have different RRF scores
    assert fused[1].score == pytest.approx(1.0 / 61.0)
    assert fused[2].score == pytest.approx(1.0 / 62.0)
    assert [h.rank for h in fused] == [1, 2, 3]
    assert all(h.retrieval_method == "hybrid_rrf" for h in fused)
    assert all(h.score_semantics == "rrf_rank_fusion_higher_is_better" for h in fused)


def test_rrf_fusion_rejects_mismatched_query_or_metadata_and_propagates_failures() -> None:
    fusion = RRFHybridRetriever()
    c1 = _make_chunk(document_id="doc_1", chunk_index=0, text="Original text")
    c1_tampered = _make_chunk(document_id="doc_1", chunk_index=0, text="Tampered text")

    with pytest.raises(ContractValidationError, match="Mismatched query_id"):
        fusion.fuse(
            "q_1",
            [_make_hit(query_id="q_other", chunk=c1, rank=1, method="dense", score=0.9)],
            [],
            top_k=3,
        )

    with pytest.raises(ContractValidationError, match="Inconsistent evidence metadata"):
        fusion.fuse(
            "q_1",
            [_make_hit(query_id="q_1", chunk=c1, rank=1, method="dense", score=0.9)],
            [_make_hit(query_id="q_1", chunk=c1_tampered, rank=1, method="sparse", score=5.0)],
            top_k=3,
        )

    class _FailingChannel:
        def retrieve_authorized(self, **kwargs):
            raise ProviderUnavailableError("dense", "Simulated dense failure")

    class _OkChannel:
        def retrieve_authorized(self, **kwargs):
            return []

    failing_hybrid = RRFHybridRetriever(
        dense_retriever=_FailingChannel(),  # type: ignore[arg-type]
        sparse_retriever=_OkChannel(),  # type: ignore[arg-type]
    )
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1"}),
    )
    with pytest.raises(ProviderUnavailableError, match="Simulated dense failure"):
        failing_hybrid.retrieve_authorized("q_1", "query", top_k=3, authorization_scope=scope)
