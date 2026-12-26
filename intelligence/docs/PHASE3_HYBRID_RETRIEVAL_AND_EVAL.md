# Phase 3: BM25 Sparse & RRF Hybrid Retrieval Architecture and Evaluation

## 1. Reproducibility & Stack Metadata

- **OS & Python:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.12.10` (CPU-only)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
  - **Pinned Revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
  - **Dimension / Format:** `384`, `float32`, L2-normalized
- **Tokenizer (`intelligence/chunking/token_chunker.py`):**
  - **Pinned Revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (eliminates reliance on mutable `main` ref)
  - **Verified SHA-256:** `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`
- **Dense Retrieval:** `faiss-cpu==1.16.1`, `faiss.IndexFlatIP(384)` (`score_semantics="cosine_similarity_higher_is_better"`)
- **Sparse Retrieval:** `rank-bm25==0.2.2` (`BM25Okapi`, `k1=1.5`, `b=0.75`, `score_semantics="bm25_unbounded_higher_is_better"`)
  - **Tokenization Strategy:** `unicodedata.normalize("NFKC", text).casefold()` followed by `re.compile(r"[^\W_]+", re.UNICODE).findall(...)`. Non-destructive: stored `TextChunk.text` and character offsets are never altered.
- **Hybrid Fusion (`RRFHybridRetriever`):**
  - Standard Reciprocal Rank Fusion: $\text{RRF}(d) = \sum_{i \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_i(d)}$
  - **Parameters:** `rrf_k=60`, 1-based rank positions, configurable `dense_candidate_k` and `sparse_candidate_k` (default `20`), `score_semantics="rrf_rank_fusion_higher_is_better"`.

## 2. Authorization & Evidence Integrity

- **Explicit Scope (`RetrievalAuthorizationScope`):** Enforces `workspace_id`, `authorized_document_ids`, and `expected_document_versions`.
- **Fail-Closed:** Missing scope (`None`) raises `InvalidEvidenceReferenceError`. Explicitly empty `authorized_document_ids=frozenset()` returns `[]` without inference or search.
- **Pre-Ranking Scope Isolation:**
  - `FaissVectorStore` constructs the `IndexFlatIP` strictly over authorized chunks.
  - `BM25SparseStore` constructs `BM25Okapi` strictly over authorized chunks so unauthorized documents never influence IDF statistics or appear in results.
  - `RRFHybridRetriever` passes the identical scope to both channels and propagates provider failures without silent degradation.
- **Evidence Integrity:** All `RetrievedEvidence` items resolve via `build_evidence_reference(query_id, chunk)` from stored `TextChunk` records; `chunk_id` remains query-independent while `evidence_id` is query-scoped.

## 3. Persistence Deferral

- Disk persistence for FAISS and BM25 indexes remains deferred until platform-owned storage interfaces (`local_runtime/storage/` and `backend/app/storage/interfaces.py`) are integrated.
- Future disk persistence must store index format version, `model_id`, `model_revision`, `dimension`, normalization strategy, and document-version mapping, use atomic writes, and avoid `pickle`.

## 4. Preliminary Synthetic Retrieval Evaluation (Not Final Research Evaluation)

Executed `.\intelligence\.venv\Scripts\python.exe -m research.experiments.preliminary_retrieval_eval` (`8` answerable queries across paraphrase, exact identifier, and distractor passages + `1` no-relevant-evidence query; `doc_secret` and stale `doc_energy` v1 excluded by scope; `rrf_k=60`, `dense_candidate_k=10`, `sparse_candidate_k=10`, `top_k=5`):

| Mode | Queries | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Mean Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense` | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 22.951 |
| `sparse` | 8 | 0.8750 | 0.8750 | 0.8750 | 0.8750 | 0.694 |
| `hybrid_rrf` | 8 | 0.8750 | 1.0000 | 1.0000 | 0.9375 | 23.562 |

- **No-relevant-evidence query (`"medieval Byzantine coinage metallurgy"`):** `dense` returned `5` hits, `hybrid_rrf` returned `5` hits, `sparse` returned `0` hits. This confirms retrieval relevance cannot be treated as claim support; claim-level verification and abstention remain essential.

## 5. CPU Performance Benchmark

Executed `.\intelligence\.venv\Scripts\python.exe -m intelligence.retrieval.fusion.benchmark` (`seed=42`, `top_k=5`, `num_queries=10`, `dense_candidate_k=20`, `sparse_candidate_k=20`, warm MiniLM model):

| Corpus Size | FAISS Build (ms) | BM25 Build (ms) | FAISS Vec Search (ms) | Query Embed (ms) | Dense E2E (ms) | Sparse BM25 (ms) | Hybrid RRF E2E (ms) | Raw Vecs (MiB) | RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 8.488 | 0.838 | 0.852 | 21.977 | 22.615 | 1.581 | 25.137 | 0.1465 | 508.94 |
| 1,000 | 62.994 | 11.287 | 5.402 | 22.735 | 27.735 | 9.498 | 37.785 | 1.4648 | 527.66 |
| 10,000 | 722.011 | 78.008 | 91.172 | 23.935 | 99.644 | 93.364 | 240.966 | 14.6484 | 717.30 |

## 6. Known Limitations

- Per-query authorized-corpus reconstruction for FAISS and `BM25Okapi` is `O(N_authorized)` per query; at `10,000` chunks on CPU, `Hybrid RRF E2E` mean latency is `240.966 ms`.
- Preliminary evaluation is a small synthetic sanity check (`8` queries) and does not support statistical claims.
- `rank_bm25` and `faiss-cpu` are not installed in the lightweight CI `tests/.venv` environment; real-index tests live in `intelligence/tests_real_model/`.
