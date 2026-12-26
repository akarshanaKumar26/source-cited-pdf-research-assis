"""Exact FAISS IndexFlatIP vector store with atomic batch validation and scope isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from intelligence.embeddings.provisioning import EXPECTED_EMBEDDING_DIMENSION
from intelligence.embeddings.sentence_transformers_provider import validate_embedding_vectors
from intelligence.pipeline.contracts import TextChunk
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope


@dataclass(frozen=True, slots=True)
class IndexedChunkRecord:
    """Internal metadata record aligned 1:1 with indexed vector rows."""

    workspace_id: str
    chunk: TextChunk
    vector: Any


def _import_numpy():
    try:
        import numpy as np
    except Exception as exc:
        raise ProviderUnavailableError(
            "numpy",
            "numpy is not installed in this environment.",
        ) from exc
    return np


def _import_faiss():
    try:
        import faiss
    except Exception as exc:
        raise ProviderUnavailableError(
            "faiss",
            "faiss-cpu is not installed in this environment.",
        ) from exc
    return faiss


class FaissVectorStore:
    """In-memory exact FAISS IndexFlatIP store (cosine similarity over L2-normalized vectors)."""

    def __init__(self, dimension: int = EXPECTED_EMBEDDING_DIMENSION) -> None:
        if dimension < 1:
            raise ContractValidationError("Vector dimension must be >= 1")
        faiss = _import_faiss()
        self._dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._records: list[IndexedChunkRecord] = []
        self._chunk_ids: set[str] = set()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def count(self) -> int:
        """Total indexed vectors (guaranteed equal to metadata record count)."""
        return len(self._records)

    @property
    def index_ntotal(self) -> int:
        return int(self._index.ntotal)

    def add_chunks(
        self,
        workspace_id: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> int:
        """Atomically validate and index chunks + normalized float32 vectors."""
        if not workspace_id or not workspace_id.strip():
            raise ContractValidationError("workspace_id must be a non-empty string")
        if not chunks and not vectors:
            return 0
        if len(chunks) != len(vectors):
            raise ContractValidationError(
                f"Chunk/vector count mismatch: {len(chunks)} chunks vs {len(vectors)} vectors"
            )

        validate_embedding_vectors(
            vectors,
            expected_count=len(chunks),
            expected_dim=self._dimension,
            require_normalized=True,
        )

        seen_batch_ids: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids or chunk.chunk_id in seen_batch_ids:
                raise ContractValidationError(f"Duplicate chunk_id rejected: {chunk.chunk_id}")
            seen_batch_ids.add(chunk.chunk_id)

        np = _import_numpy()
        matrix = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if matrix.shape != (len(chunks), self._dimension):
            raise ContractValidationError(
                f"Invalid matrix shape {matrix.shape}; expected ({len(chunks)}, {self._dimension})"
            )

        # All validation succeeded; mutate index and metadata together.
        self._index.add(matrix)
        for i, chunk in enumerate(chunks):
            self._records.append(
                IndexedChunkRecord(
                    workspace_id=workspace_id,
                    chunk=chunk,
                    vector=matrix[i],
                )
            )
            self._chunk_ids.add(chunk.chunk_id)
        return len(chunks)

    def search_authorized(
        self,
        query_vector: list[float],
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope,
        requested_document_ids: list[str] | None = None,
    ) -> list[tuple[TextChunk, float]]:
        """Execute exact IndexFlatIP search strictly over authorized chunks."""
        if top_k < 1:
            raise ContractValidationError("top_k must be >= 1")

        validate_embedding_vectors(
            [query_vector],
            expected_count=1,
            expected_dim=self._dimension,
            require_normalized=True,
        )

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
        ]
        if not authorized_records:
            return []

        faiss = _import_faiss()
        np = _import_numpy()
        scoped_index = faiss.IndexFlatIP(self._dimension)
        scoped_matrix = np.ascontiguousarray(
            np.vstack([rec.vector for rec in authorized_records]).astype(np.float32)
        )
        scoped_index.add(scoped_matrix)

        q_arr = np.ascontiguousarray(np.asarray([query_vector], dtype=np.float32))
        k = min(top_k, len(authorized_records))
        scores, indices = scoped_index.search(q_arr, k)

        # Collect all authorized scores and apply deterministic tie-breaking before slicing top_k
        # when ties span the boundary; for small/MVP exact search, scoring all authorized_records
        # guarantees exact tie-breaking.
        if len(authorized_records) > k:
            all_scores, all_indices = scoped_index.search(q_arr, len(authorized_records))
            raw_pairs = [
                (authorized_records[int(idx)].chunk, float(score))
                for score, idx in zip(all_scores[0], all_indices[0], strict=True)
                if int(idx) >= 0
            ]
        else:
            raw_pairs = [
                (authorized_records[int(idx)].chunk, float(score))
                for score, idx in zip(scores[0], indices[0], strict=True)
                if int(idx) >= 0
            ]

        raw_pairs.sort(
            key=lambda pair: (
                -pair[1],
                pair[0].document_id,
                pair[0].document_version,
                pair[0].page_number,
                pair[0].chunk_index,
                pair[0].chunk_id,
            )
        )
        return raw_pairs[:k]
