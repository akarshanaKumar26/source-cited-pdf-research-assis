# Intelligence Engine Release Candidate (P7-I1)

**Branch:** `feature/intelligence-embeddings`  
**Base Checkpoint:** `3316964ce5d03d8eb9dc96991b4ce03eb8ad011e`  
**Status:** Release Candidate for Platform Integration (`P7-I1`); not yet merged to `main`.

---

## 1. Frozen Provisional Local MVP Configuration

| Component | Provisional Default / Pinned Artifact | Revision / Digest / Checksum | Notes |
| --- | --- | --- | --- |
| PDF Extraction | `PyMuPDFExtractor` (`pymupdf==1.28.2`) | — | Text-based PDFs only; AGPLv3 / commercial licensing review pending before product distribution. |
| Normalization | `DeterministicTextNormalizer` | — | NFC + deterministic whitespace; preserves `U+200C`, `U+200D`, combining marks, and exact character offsets. |
| Chunking | `MiniLMTokenChunker` | `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `tokenizer.json` SHA-256: `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`. |
| Embeddings | `SentenceTransformersProvider` (`all-MiniLM-L6-v2`, CPU, 384-d L2-normalized `float32`) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Loaded with `local_files_only=True` during private execution. |
| Retrieval (Provisional Default) | `FaissDenseRetriever` (`FaissVectorStore` `IndexFlatIP`) | `faiss-cpu==1.16.1` | Dense retrieval is the provisional default; `BM25SparseRetriever` (`rank-bm25==0.2.2`) and `RRFHybridRetriever` (`rrf_k=60`) are independently configurable. |
| Local LLM | Ollama `0.40.26` (`http://127.0.0.1:11434`, `qwen3:1.7b`, `Q4_K_M`, `num_ctx=2048`, `think=False`) | Manifest `sha256:8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`; Weights `sha256:3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6` | Loopback-only (`trust_env=False`). |
| Claim Verification | `NLIEvidenceVerifier` (`cross-encoder/nli-deberta-v3-xsmall`, CPU) | `a150876415327c80daeff35ca6f68f5ed8cf5c24` (`apache-2.0`); `model.safetensors` SHA-256 `4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9` | `trust_remote_code=False`, `local_files_only=True`. |
| Consistency & Relevance | Dimension-aware quantity/unit consistency + MiniLM semantic relevance + prompt-injection guard | — | Rejects unit/magnitude mismatches (`120 Pa` vs `120 kPa`), irrelevant facts, and instruction-following outputs. |
| Citations & Answering | `DeterministicCitationResolver` + `ConservativeSelectiveAnswerer` | — | Ordinary QA requires verification (`require_verification=True` enforced); Experiment E recovery is **disabled** for ordinary QA. |

---

## 2. Dependency Tiers & CI Compatibility

- **Lightweight CI Tier (`tests/.venv` / GitHub Actions `python-quality`):**
  - Installs `backend/requirements.txt`, `requirements-dev.txt`, and `intelligence/requirements-phase2.lock.txt` (`pymupdf==1.28.2`, `tokenizers==0.23.3`, `huggingface-hub==2.8.0`, `pydantic==2.14.4`).
  - Does **not** install `torch`, `sentence-transformers`, `faiss-cpu`, or `rank-bm25`.
  - Note: `origin/main` (`c893737970ebce970353bcb74ceb9bed049cd9fb`) already includes PR #4 (`fix/ci-tokenizer-provisioning`: `scripts/validation/requirements-ci.txt` and updated `.github/workflows/ci.yml`), which `feature/intelligence-embeddings` will pick up when rebased/merged in the PR flow.
- **Full Real-Model Local Runtime Tier (`intelligence/.venv`):**
  - Adds `intelligence/requirements-embeddings.lock.txt` (`torch==2.16.0+cpu` via `--extra-index-url https://download.pytorch.org/whl/cpu`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `safetensors==0.8.0`), `intelligence/requirements-faiss.lock.txt` (`faiss-cpu==1.16.1`), `intelligence/requirements-sparse.lock.txt` (`rank-bm25==0.2.2`), and `intelligence/requirements-llm.lock.txt` (`httpx==0.29.0`).

---

## 3. Research Baseline Preservation & Experiment E Trigger Audit

### Preserved Baselines (P6-I9)
- **Original 6-query preliminary benchmark (`research/experiments/verified_rag_experiments.py`):**
  - Experiment A (unverified dense): `2/6`
  - Experiment B (prompted abstention): `5/6`
  - Experiment C (verified dense): `3/6` (`160.13 ms` verification overhead)
  - Experiment D (verified hybrid RRF): `3/6`
  - Experiment E (verified dense + bounded recovery): `3/6` (`0/6` real recovery successes, `+4.12 s` mean recovery overhead)
  - Unsupported accepted claims in verified mode: `1/6`
- **16-case NLI verification regression set** (formerly held-out, now exposed and treated strictly as a regression suite): `14/16` accuracy.

### Experiment E Trigger Audit (`intelligence/pipeline/recovery.py`)
In `intelligence/pipeline/recovery.py` (lines 178–192):
```python
should_recover = (
    init_outcome != "answered"
    and diag.primary_category in recoverable_categories
    and len(retrieved_evidence) > 0
)
```
where `recoverable_categories` includes `"invalid_citation_reference"`, `"irrelevant_generated_claim"`, `"unsupported_generated_claim"`, `"malformed_generated_output"`, `"insufficient_retrieved_evidence"`, and `"supported_partial_answer"`.  
Because none of the 6 preliminary queries achieved `init_outcome == "answered"` on the first pass (each was either `abstained` or `partially_answered`) and all 6 had retrieved evidence, recovery triggered on `6/6` queries (`+4.12 s` overhead, `0/6` recovery successes). Remaining bottlenecks include NLI false rejections on unit-converted or paraphrased claims and `num_ctx=2048` context-budget heuristic limits. Accordingly, **Experiment E remains strictly experimental and disabled for ordinary user-facing QA**.

---

## 4. Explicit Release-Candidate Limitations

1. **Small preliminary evaluation sets:** Current accuracy numbers (`2/6`–`5/6` on 6 queries, `14/16` on the NLI regression set) are preliminary and not statistically powered.
2. **No fresh untouched test set yet:** The 16-case NLI suite is now an exposed regression set; a fresh held-out evaluation benchmark is deferred to Phase 2+ research.
3. **OCR deferred:** `PyMuPDFExtractor` supports text-based PDFs only; scanned/image PDFs are flagged as `suspected_scanned` without OCR fallback.
4. **PyMuPDF licensing unresolved:** `pymupdf==1.28.2` carries AGPLv3/commercial licensing implications that require supervisor/owner resolution before product distribution.
5. **Dense baseline vs hybrid tuning pending:** Dense FAISS (`IndexFlatIP`) is the provisional default; hybrid RRF weights/depths (`dense_candidate_k=20`, `sparse_candidate_k=20`, `rrf_k=60`) have not been tuned at scale.
6. **Qwen3 1.7B context & formatting limits:** `num_ctx=2048` (`Q4_K_M`, `think=False`) limits multi-document context packing and can still produce malformed JSON or partial coverage on complex queries.
7. **DeBERTa NLI false rejections:** `cross-encoder/nli-deberta-v3-xsmall` can still reject valid paraphrased or unit-converted claims despite deterministic pre-checks.
8. **Experiment E disabled for ordinary QA:** Bounded recovery adds ~4.12 s latency without improving accuracy (`3/6`) and is excluded from ordinary QA.
9. **CPU-only inference latency:** Embedding and NLI verification run on CPU (`160.13 ms` mean verification overhead on 6 queries); larger document batches will scale linearly.
10. **Platform integration pending:** Authoritative SQLite `TextChunk` persistence, background worker index rebuilds, Supabase/local auth enforcement, and frontend wiring remain owned by Member 2 (`backend/`, `local_runtime/`, `worker/`, `frontend/`).
