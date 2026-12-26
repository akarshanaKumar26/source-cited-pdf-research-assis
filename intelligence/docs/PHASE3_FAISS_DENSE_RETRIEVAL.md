# Phase 3: FAISS Dense Retrieval Implementation

## 1. Overview

This document records the Stage B (`P6-I3`) implementation of local exact dense vector indexing and authorization-aware semantic retrieval using `faiss-cpu` (`faiss.IndexFlatIP`, dimension `384`) and `SentenceTransformersProvider` (`sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`).

Implemented modules:
- `intelligence/retrieval/dense/authorization.py`: `RetrievalAuthorizationScope`
- `intelligence/retrieval/dense/faiss_store.py`: `FaissVectorStore`, `IndexedChunkRecord`
- `intelligence/retrieval/dense/faiss_retriever.py`: `FaissDenseRetriever`
- `intelligence/retrieval/dense/benchmark.py`: Reproducible CPU benchmark (`python -m intelligence.retrieval.dense.benchmark`)
- `intelligence/requirements-faiss.txt` and `intelligence/requirements-faiss.lock.txt`

## 2. Exact Retrieval Rationale (`faiss.IndexFlatIP`)

- **Index Type:** `faiss.IndexFlatIP(384)` over contiguous `float32` L2-normalized vectors.
- **Score Equivalence:** Because all indexed chunk vectors and query vectors are validated to have unit L2 norm ($\|v\|_2 = 1$), inner product equals cosine similarity (`score_semantics="cosine_similarity_higher_is_better"`).
- **Research Baseline:** Exact flat inner-product search eliminates approximate nearest-neighbor (ANN) recall variance (HNSW, IVF, PQ), ensuring deterministic ranking and reproducible ablation experiments against BM25 and Reciprocal Rank Fusion (RRF).
- **Deterministic Tie-Breaking:** Ties in similarity score are broken deterministically by `(document_id, document_version, page_number, chunk_index, chunk_id)`.

## 3. Authorization Context (TD-01) and Scope-Constrained Search

- **Interface Finding:** The existing `DenseRetriever.retrieve(query_id, query_text, top_k, document_ids=None)` protocol does not accept an explicit authorization scope parameter. Modifying `DenseRetriever` or shared contracts was avoided during this task.
- **Fail-Closed Design:**
  - `FaissDenseRetriever.retrieve_authorized(...)` requires an explicit application-resolved `RetrievalAuthorizationScope` (`workspace_id`, `authorized_document_ids`, `expected_document_versions`).
  - `FaissDenseRetriever.retrieve(...)` fails closed with `InvalidEvidenceReferenceError` unless a `default_scope` was explicitly bound at construction.
  - Client-supplied `requested_document_ids` may only intersect (`narrow_document_ids`) the authorized set, never expand it.
  - Empty `authorized_document_ids` (`frozenset()`) short-circuits immediately and returns `[]` without invoking embedding inference or FAISS search.
- **Scope-Constrained Search vs. Post-Filtering:**
  - `FaissVectorStore.search_authorized(...)` filters `IndexedChunkRecord` entries by `workspace_id`, `document_id`, and `document_version` *before* running exact `IndexFlatIP` scoring over the authorized subset.
  - This guarantees that high-scoring unauthorized, cross-workspace, or stale-version chunks cannot crowd out authorized chunks from `top_k`.
  - **Trade-off:** For the initial research MVP, building a temporary `IndexFlatIP` over the authorized subset incurs `O(N_authorized)` array assembly per query. At `10,000` vectors on CPU, this measured ~`70.20 ms` mean vector query latency. Future scale optimizations can use `faiss.IDSelectorBatch` (if supported by the index/platform) or per-workspace/document index partitioning.

## 4. Validation and Integrity Guarantees

- **Atomic Batch Indexing (`add_chunks`):** Validates non-empty `workspace_id`, chunk/vector count equality, dimension (`384`), finite values (rejects `NaN`/`Inf`), unit L2 normalization, and global/in-batch `chunk_id` uniqueness *before* mutating `self._index` or `self._records`.
- **1:1 Metadata Alignment:** `FaissVectorStore.count == FaissVectorStore.index_ntotal` is preserved as an invariant; FAISS row positions are internal implementation details and are never exposed as persistent evidence identifiers.
- **Canonical Contract Compliance:** `FaissDenseRetriever` constructs `RetrievedEvidence` using `build_evidence_reference(query_id, chunk)` so `original_text`, `document_id`, `document_version`, and `page_number` resolve strictly from indexed `TextChunk` records.

## 5. Persistence Deferral

Disk persistence for FAISS indexes and metadata is intentionally deferred:
- `intelligence/` does not own local filesystem storage abstractions (`local_runtime/storage/` and `backend/app/storage/interfaces.py` are Member 2 owned).
- Future platform-storage integration for local-private disk persistence must include:
  - Explicit index format version, `model_id`, `model_revision`, and `dimension` metadata validation on load.
  - Atomic write-and-rename semantics for index and chunk metadata files.
  - Safe serialization (JSON/Parquet/SQLite metadata + `faiss.write_index`; never `pickle`).

## 6. Dependencies and CI Isolation

- Installed in `intelligence/.venv` (Python `3.12.10` on Windows): `faiss-cpu==1.16.1`, `numpy==2.5.5`, `packaging==26.4` (verified with `pip check`).
- `intelligence/retrieval/dense/faiss_store.py` lazily imports `numpy` and `faiss` so that lightweight CI tests (`intelligence/tests/test_dense_retrieval_lightweight.py`) run in `tests/.venv` without installing `faiss-cpu`, `numpy`, or `torch`.
- Real `faiss-cpu` and offline PDF-to-retrieval tests live in `intelligence/tests_real_model/test_faiss_dense_retrieval.py`.

## 7. CPU Benchmark Results

Executed via `.\intelligence\.venv\Scripts\python.exe -m intelligence.retrieval.dense.benchmark` (`seed=42`, `top_k=5`, `num_queries=10`, CPU execution, `all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` warmed up once prior to timed queries):

| Vector Count | Dim | Index Build (ms) | Vector Query Mean (ms) | Vector Query Max (ms) | E2E Query Mean (ms) | E2E Query Max (ms) | Raw Vectors (MiB) | Process RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 384 | 3.682 | 0.277 | 0.643 | 10.253 | 11.334 | 0.1465 | 508.91 |
| 1,000 | 384 | 45.586 | 5.616 | 8.056 | 16.976 | 19.875 | 1.4648 | 527.90 |
| 10,000 | 384 | 394.365 | 70.199 | 247.506 | 71.969 | 103.198 | 14.6484 | 706.44 |

*Note:* `Process RSS (MiB)` reflects total Python process working set (including loaded PyTorch and MiniLM model weights) measured via Windows `GetProcessMemoryInfo`.
