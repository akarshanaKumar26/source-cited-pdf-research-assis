# Project Scope

## 1. Product Objective

Build a functional, responsive, production-capable **Source-Cited PDF Research Assistant** that enables users to upload PDF documents, ask research questions, inspect page-accurate inline citations tied to exact source passages, and rely on controlled abstention when evidence is missing or contradicted.

The product is architected to support two workspace privacy modes using shared intelligence interfaces:

- **Local-Private Mode:** PDFs remain on the user's device; extraction, chunking, CPU embeddings, FAISS vector search, SQLite metadata, and local Ollama inference/verification execute locally with zero document content transmitted to cloud services.
- **Cloud-Synced Mode (Planned Phase 8):** Authenticated workspaces powered by **Supabase** (cloud authentication, managed PostgreSQL with `pgvector`, private PDF object storage, workspace/document/conversation persistence, and row-level security), cloud document processing, configurable inference providers, and explicit synchronization consent.

## 2. Research Objective

Experimentally evaluate whether **claim-level evidence verification** and **selective answering (controlled abstention)** reduce unsupported claims while preserving useful answer coverage across four planned experiment groups:

- **Group A:** Dense citation-based RAG without separate verification.
- **Group B:** Dense citation-based RAG with prompted abstention.
- **Group C:** Dense citation-based RAG with claim-level verification and selective answering.
- **Group D (Optional):** Hybrid retrieval (dense + sparse via RRF) with claim-level verification.

## 3. Functional Requirements (Target System)

1. **Workspace & Privacy Management:** Create/manage `local_private` and `cloud_synced` workspaces with explicit sync consent.
2. **PDF Ingestion & Processing:** Page-aware PDF text extraction, normalization, and chunking preserving document ID, chunk ID, and PDF page numbers.
3. **Hybrid Retrieval:** Dense vector retrieval (FAISS locally, pgvector in cloud), sparse BM25 retrieval, and Reciprocal Rank Fusion (RRF).
4. **Source-Cited Generation:** Answer generation producing structured claims linked to deterministic `evidence_id` references.
5. **Claim-Level Verification & Abstention:** Separate verification pass classifying each claim as `supported`, `contradicted`, or `insufficient`, followed by deterministic evidence ID validation and controlled abstention.
6. **Interactive PDF Viewer:** Responsive web UI (desktop & mobile) with PDF.js rendering and click-to-highlight source citations.

## 4. Initial MVP Scope (Phases 1–6)

- Local-private single-user workflow.
- FastAPI backend + Next.js responsive frontend + reusable `intelligence/` package.
- PyMuPDF text extraction + custom page-aware chunker.
- `all-MiniLM-L6-v2` embeddings on CPU + FAISS local index + SQLite metadata.
- Ollama local inference (`qwen3:4b` primary candidate, `qwen3:1.7b` fallback candidate).
- Claim-level verification, deterministic evidence ID checks, and controlled abstention.
- PDF.js document viewer with citation navigation.

## 5. Explicitly Excluded from Initial MVP

- Native Android and iOS mobile applications.
- Native desktop GUI (Electron/Tauri).
- LLM training or fine-tuning.
- Complex figure/diagram understanding.
- Advanced multi-column/complex table extraction.
- Optical Character Recognition (Tesseract OCR — deferred).
- Enterprise administration / multi-tenant SSO.
- Docker, Docker Compose, and Kubernetes orchestration (permanently excluded; native runtimes and managed cloud services are used instead).
- Unnecessary microservices or external LLM orchestration frameworks (no LangChain, no LlamaIndex).
- Sentry, OpenTelemetry, and advanced observability (deferred).
