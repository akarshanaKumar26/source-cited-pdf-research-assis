# Intelligence-to-Platform Integration Guide (P6-I9)

This document specifies how Member 2's platform (`backend/`, `local_runtime/`, `worker/`) should integrate the completed `intelligence/` package under the approved shared architecture:
- **Original PDFs:** Workspace-scoped filesystem (platform-owned).
- **Extracted Pages & Chunks:** Authoritative SQLite persistence (platform-owned).
- **FAISS & BM25:** Derived retrieval indexes rebuilt or updated from persisted `TextChunk` records.
- **Authorization & Job Lifecycle:** Platform-owned (`RetrievalAuthorizationScope`, `ProcessingJob`).

---

## 1. Ingestion & Embedding Generation from Persisted Chunks

```python
from pathlib import Path
from intelligence.chunking.token_chunker import MiniLMTokenChunker
from intelligence.config.settings import IntelligenceConfig
from intelligence.embeddings import EmbeddingConfig, SentenceTransformersProvider
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer

# Reuse singleton providers across worker jobs / app lifespan
embedder = SentenceTransformersProvider(local_files_only=True)
ingest_orch = IntelligenceOrchestrator(
    config=IntelligenceConfig(),
    extractor=PyMuPDFExtractor(),
    normalizer=DeterministicTextNormalizer(),
    chunker=MiniLMTokenChunker(local_files_only=True),
    embedder=embedder,
)

# Stage 1: Extract & chunk PDF -> platform persists PageExtraction and TextChunk rows to SQLite
pages, chunks = ingest_orch.extract_and_chunk_document(
    pdf_path=Path(internal_pdf_path),
    document_id=doc_id,
    document_version=doc_version,
)

# Stage 2: Generate embeddings from persisted canonical TextChunk records
vectors: list[list[float]] = embedder.embed_texts(
    [c.text for c in chunks],
    EmbeddingConfig(device="cpu", batch_size=16, normalize_embeddings=True),
)
```

---

## 2. Building, Invalidating, and Rebuilding Derived Indexes

- **Build from SQLite:** Load all active `TextChunk` records for a workspace (`document_version == current_ready_version`) and index them atomically:
  ```python
  from intelligence.retrieval.dense import FaissVectorStore, FaissDenseRetriever
  from intelligence.retrieval.sparse import BM25SparseStore, BM25SparseRetriever
  from intelligence.retrieval.fusion import RRFHybridRetriever

  faiss_store = FaissVectorStore(dimension=384)
  faiss_store.add_chunks(workspace_id, chunks, vectors)

  bm25_store = BM25SparseStore(k1=1.5, b=0.75)
  bm25_store.add_chunks(workspace_id, chunks)
  ```
- **Version Isolation & Document Deletion:** Whenever a document is deleted, re-uploaded (`document_version + 1`), or workspace permissions change:
  1. **Immediate scope enforcement:** Update `RetrievalAuthorizationScope` immediately—remove deleted `document_id`s from `authorized_document_ids` and update `expected_document_versions[document_id] = new_version` so stale or deleted chunks are never returned even before an index rebuild completes.
  2. **Background rebuild:** Rebuild the derived `FaissVectorStore` and `BM25SparseStore` from active SQLite `TextChunk` rows during background worker maintenance.
- **Provisional Defaults (`intelligence/config/settings.py`):** `IntelligenceConfig()` freezes dense FAISS retrieval (`method="dense"`, `top_k=5`), `qwen3:1.7b` (`num_ctx=2048`, `think=False`), and mandatory verification (`require_verification=True`) for ordinary QA.

---

## 3. Trusted `RetrievalAuthorizationScope` & `answer_question_authorized()`

The platform MUST construct `RetrievalAuthorizationScope` from authenticated workspace/document ownership in SQLite/Supabase (never trusting client-supplied `workspace_id` or `document_ids`):

```python
from intelligence.abstention import ConservativeSelectiveAnswerer
from intelligence.citations.resolver import DeterministicCitationResolver
from intelligence.generation.structured_generator import OllamaAnswerGenerator
from intelligence.pipeline.contracts import QuestionRequest
from intelligence.providers.ollama_provider import OllamaLLMProvider
from intelligence.retrieval.dense import RetrievalAuthorizationScope
from intelligence.verification import AtomicClaimExtractor, DebertaNLIProvider, NLIEvidenceVerifier

# App-lifespan singletons
ollama_provider = OllamaLLMProvider()
nli_provider = DebertaNLIProvider(local_files_only=True)

qa_orch = IntelligenceOrchestrator(
    config=IntelligenceConfig(),
    embedder=embedder,
    retriever=FaissDenseRetriever(faiss_store, embedder),
    sparse_retriever=BM25SparseRetriever(bm25_store),
    hybrid_retriever=RRFHybridRetriever(
        FaissDenseRetriever(faiss_store, embedder),
        BM25SparseRetriever(bm25_store),
    ),
    provider=ollama_provider,
    generator=OllamaAnswerGenerator(provider=ollama_provider, max_retries=1),
    verifier=NLIEvidenceVerifier(
        nli_provider=nli_provider,
        relevance_embedder=embedder,
    ),
    citation_resolver=DeterministicCitationResolver(),
    selective_answerer=ConservativeSelectiveAnswerer(),
    claim_extractor=AtomicClaimExtractor(),
)

# Per-request call:
scope = RetrievalAuthorizationScope(
    workspace_id=verified_workspace_id,
    authorized_document_ids=frozenset(verified_doc_ids),
    expected_document_versions=verified_doc_versions_dict,
)
response = qa_orch.answer_question_authorized(request, authorization_scope=scope)
```

---

## 4. Structured Error Propagation & Readiness

- **Error Translation:**
  - `InvalidEvidenceReferenceError` → HTTP `403` / `400` (`ErrorResponse`, never leak internal paths).
  - `ContractValidationError` → HTTP `422` (`ErrorResponse`).
  - `ProviderUnavailableError` (Ollama down, NLI model missing, timeout) → HTTP `503` (`retryable=True`, never disguised as `insufficient_evidence`).
- **Retrieval Readiness Check:** At startup or `/api/status`:
  1. Verify `resolve_local_model_snapshot(local_files_only=True)` and `resolve_local_nli_snapshot(local_files_only=True)` succeed.
  2. Probe `GET http://127.0.0.1:11434/api/version` (`trust_env=False`) to confirm local Ollama is reachable.
