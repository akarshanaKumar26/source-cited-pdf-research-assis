"""Deterministic BM25 sparse retrieval over authorized TextChunk corpora."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from intelligence.citations.evidence_ids import build_evidence_reference
from intelligence.config.settings import RetrievalConfig
from intelligence.pipeline.contracts import RetrievedEvidence, TextChunk
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    ProviderUnavailableError,
)
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministic Unicode-aware lexical tokenizer for BM25 indexing and querying.

    Normalizes with NFKC + casefold and extracts Unicode alphanumeric tokens
    without modifying stored chunk text or citation character offsets.
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_RE.findall(normalized)


def _import_rank_bm25():
    try:
        from rank_bm25 import BM25Okapi
    except Exception as exc:
        raise ProviderUnavailableError(
            "rank_bm25",
            "rank-bm25 is not installed in this environment.",
        ) from exc
    return BM25Okapi


@dataclass(frozen=True, slots=True)
class IndexedSparseRecord:
    """Internal BM25 corpus entry aligned with a stored TextChunk."""

    workspace_id: str
    chunk: TextChunk
    tokens: tuple[str, ...]


class BM25SparseStore:
    """In-memory BM25Okapi store computing IDF statistics strictly over authorized chunks."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0.0:
            raise ContractValidationError("BM25 k1 must be > 0")
        if not (0.0 <= b <= 1.0):
            raise ContractValidationError("BM25 b must be in [0.0, 1.0]")
        self._k1 = k1
        self._b = b
        self._records: list[IndexedSparseRecord] = []
        self._chunk_ids: set[str] = set()

    @property
    def k1(self) -> float:
        return self._k1

    @property
    def b(self) -> float:
        return self._b

    @property
    def count(self) -> int:
        return len(self._records)

    def add_chunks(self, workspace_id: str, chunks: list[TextChunk]) -> int:
        """Atomically validate and index chunks for BM25 sparse retrieval."""
        if not workspace_id or not workspace_id.strip():
            raise ContractValidationError("workspace_id must be a non-empty string")
        if not chunks:
            return 0

        seen_batch_ids: set[str] = set()
        prepared: list[IndexedSparseRecord] = []
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids or chunk.chunk_id in seen_batch_ids:
                raise ContractValidationError(f"Duplicate chunk_id rejected: {chunk.chunk_id}")
            seen_batch_ids.add(chunk.chunk_id)
            prepared.append(
                IndexedSparseRecord(
                    workspace_id=workspace_id,
                    chunk=chunk,
                    tokens=tuple(tokenize_for_bm25(chunk.text)),
                )
            )

        self._records.extend(prepared)
        self._chunk_ids.update(seen_batch_ids)
        return len(prepared)

    def search_authorized(
        self,
        query_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope,
        requested_document_ids: list[str] | None = None,
    ) -> list[tuple[TextChunk, float]]:
        """Rank strictly authorized chunks with BM25Okapi computed over the authorized corpus."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ContractValidationError("query_text must be a non-empty string")
        if top_k < 1:
            raise ContractValidationError("top_k must be >= 1")
        if not self._records:
            return []

        allowed_doc_ids = authorization_scope.narrow_document_ids(requested_document_ids)
        if not allowed_doc_ids:
            return []

        authorized_records = [
            rec
            for rec in self._records
            if authorization_scope.is_chunk_authorized(
                workspace_id=rec.workspace_id,
                document_id=rec.chunk.document_id,
                document_version=rec.chunk.document_version,
                allowed_doc_ids=allowed_doc_ids,
            )
            and len(rec.tokens) > 0
        ]
        if not authorized_records:
            return []

        query_tokens = tokenize_for_bm25(query_text)
        if not query_tokens:
            return []

        bm25_cls = _import_rank_bm25()
        corpus = [list(rec.tokens) for rec in authorized_records]
        bm25 = bm25_cls(corpus, k1=self._k1, b=self._b)
        scores = bm25.get_scores(query_tokens)

        scored_hits: list[tuple[TextChunk, float]] = [
            (rec.chunk, float(score))
            for rec, score in zip(authorized_records, scores, strict=True)
            if float(score) > 0.0
        ]
        scored_hits.sort(
            key=lambda pair: (
                -pair[1],
                pair[0].document_id,
                pair[0].document_version,
                pair[0].page_number,
                pair[0].chunk_index,
                pair[0].chunk_id,
            )
        )
        return scored_hits[:top_k]


class BM25SparseRetriever:
    """Authorization-aware BM25 sparse retriever implementing SparseRetriever."""

    def __init__(
        self,
        sparse_store: BM25SparseStore,
        retrieval_config: RetrievalConfig | None = None,
        default_scope: RetrievalAuthorizationScope | None = None,
    ) -> None:
        self._store = sparse_store
        self._retrieval_config = retrieval_config or RetrievalConfig(
            retrieval_config_id="sparse_bm25_top5_v1",
            method="sparse",
            top_k=5,
        )
        self._default_scope = default_scope

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """SparseRetriever protocol method; fails closed without an authorization scope."""
        if self._default_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope; call retrieve_authorized() with "
                "application-resolved RetrievalAuthorizationScope."
            )
        return self.retrieve_authorized(
            query_id=query_id,
            query_text=query_text,
            top_k=top_k,
            authorization_scope=self._default_scope,
            requested_document_ids=document_ids,
        )

    def retrieve_authorized(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope | None,
        requested_document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """Return top-k authorized BM25 RetrievedEvidence items."""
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

        hits = self._store.search_authorized(
            query_text=query_text,
            top_k=top_k,
            authorization_scope=authorization_scope,
            requested_document_ids=requested_document_ids,
        )
        return [
            RetrievedEvidence(
                query_id=query_id,
                retrieval_config_id=self._retrieval_config.retrieval_config_id,
                evidence=build_evidence_reference(query_id, chunk),
                retrieval_method="sparse",
                score=score,
                score_semantics="bm25_unbounded_higher_is_better",
                rank=rank_idx,
            )
            for rank_idx, (chunk, score) in enumerate(hits, start=1)
        ]
