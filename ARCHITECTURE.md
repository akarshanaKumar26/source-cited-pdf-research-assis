# System Architecture

## 1. Architectural Overview

The repository is structured as a modular monorepo separating presentation, application API, reusable intelligence, local runtime, background workers, and research evaluation. Both `local_private` and `cloud_synced` modes share the exact same `intelligence/` pipeline and `contracts/` data schemas—never duplicate intelligence logic across runtimes.

## 2. Layers

### Presentation Layer (`frontend/`)
- Next.js (App Router), React, TypeScript, Tailwind CSS.
- Responsive desktop and mobile layouts.
- Planned PDF.js viewer for page-accurate citation highlighting.
- Communicates with the backend/local runtime via versioned REST APIs (`/api/v1/...`).

### Application Layer (`backend/`)
- FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic.
- Manages workspaces, document lifecycle (`pending`, `processing`, `ready`, `failed`), authentication (planned), synchronization consent (planned), and API routing.
- Delegates all PDF processing, retrieval, generation, and verification to `intelligence/`.

### Intelligence Layer (`intelligence/`)
- Pure Python reusable package owning:
  - `ingestion/` & `preprocessing/`: PyMuPDF extraction and text normalization.
  - `chunking/`: Custom page-aware chunker preserving page numbers and offsets.
  - `embeddings/`: Sentence Transformers (`all-MiniLM-L6-v2`, CPU-first).
  - `retrieval/`: Dense (FAISS / pgvector), sparse (`rank_bm25`), and Reciprocal Rank Fusion (`fusion/`).
  - `providers/`: Configurable model-provider interface (Ollama local runtime first).
  - `generation/`: Structured claim generation with evidence references.
  - `verification/`: Separate claim-level verification pass (`supported`, `contradicted`, `insufficient`).
  - `citations/` & `abstention/`: Deterministic `evidence_id` validation and selective answering logic.

### Data Layer (`backend/app/database/`, `backend/app/storage/`, `infrastructure/database/`)
- **Local-Private:** SQLite metadata + local filesystem PDFs + local FAISS index files. Local-private documents, extracted text, embeddings, prompts, answers, and conversations must never be transmitted through a hosted backend or Supabase.
- **Cloud-Synced (Planned Phase 8):** **Supabase** (managed PostgreSQL + `pgvector`, Supabase Auth, and private Supabase Storage buckets with Row-Level Security). Cloudflare R2 remains a documented future alternative, not an active MVP dependency.

### Local & Cloud Runtimes (`local_runtime/`, `worker/`)
- **Local Runtime (`local_runtime/`):** Companion local service/storage configuration ensuring offline-capable operation with zero cloud leakage.
- **Background Worker (`worker/`):** Planned Celery + Redis worker for asynchronous document ingestion and indexing.

## 3. Core Data Flows (Planned)

### Document Ingestion Flow
1. User uploads PDF to workspace (`local_private` or `cloud_synced`).
2. Storage saves raw PDF; metadata record created with status `pending`.
3. Ingestion extracts per-page text (`PageExtraction`), normalizes text, and creates `TextChunk` records with deterministic `chunk_id` and `page_number`.
4. Embeddings are computed on CPU and indexed in FAISS (local) or pgvector (cloud). Status transitions to `ready` (or `failed` on error).

### Question-Answering & Claim Verification Flow
1. User submits query for a workspace/document set.
2. Retrieval fetches top-k `RetrievedEvidence` items, assigning each a deterministic `evidence_id`.
3. Generator produces an answer decomposed into discrete `GeneratedClaim` items referencing `evidence_id`s.
4. **Deterministic Validation:** System verifies every cited `evidence_id` exists in the retrieved set and matches its `document_id`, `chunk_id`, and `page_number`.
5. **Verification Pass:** A separate verifier evaluates each claim against its cited evidence, outputting `supported`, `contradicted`, or `insufficient`.
6. **Controlled Abstention:** Unsupported or contradicted claims are filtered or trigger selective abstention; the final `AnswerResponse` includes verified `CitationReference` objects.

## 4. Privacy Boundaries

- Documents in `local_private` workspaces **must never** be uploaded to cloud storage or sent to external inference APIs.
- Cloud synchronization requires explicit user consent and is scoped strictly to `cloud_synced` workspaces.
- Extracted PDF text is treated as **untrusted data** to mitigate prompt-injection attacks.

## 5. Deployment & Runtime Configurations (Docker-Free)

- **Local Development:** Native Node.js/npm (Next.js), Python `.venv` + Uvicorn (FastAPI), SQLite + FAISS + local filesystem + native Ollama (`local_private`). Native PostgreSQL installation is **not** a mandatory development prerequisite; hosted Supabase development projects will be used when cloud integration begins (no Docker-based Supabase local workflow).
- **Production Deployment (Planned):** Render native Python runtime (FastAPI), Render Static Site (frontend where compatible), **Supabase** (Auth, managed PostgreSQL + `pgvector`, private object storage), configurable cloud AI inference provider, and GitHub Actions CI. Redis/Celery remain deferred pending background worker review.

## 6. Integration Contracts

All cross-module data structures are defined in `contracts/schemas/` and documented in `contracts/README.md`.
