# Technology Stack

## 1. Host Environment & Runtime Constraints

- **Operating System:** Windows-compatible development workflow (PowerShell).
- **Hardware Profiles:**
  - Member 1 (HP Victus): Intel Core i5, 24 GB DDR4 RAM, NVIDIA GTX 1650 (4 GB VRAM).
  - Member 2 (ThinkPad): Intel Core i5, 8 GB RAM (must not be required to run full local AI inference).
- **Runtime Policy:** Prefer Python 3.11 or 3.12 and Node.js LTS. On the Phase 0 initialization host, **Python 3.14.0** and **Node.js v24.15.0 (npm 11.12.1)** are installed and verified for the foundation skeleton; Python 3.11/3.12 remains recommended for downstream ML/AI package compatibility (e.g., PyTorch/FAISS wheels) in Phases 2–3.
- **Cost & GPU Policy:** Zero mandatory paid AI APIs or paid hosting for local MVP. Embeddings run on CPU initially. Do not assume `qwen3:4b` fits entirely in 4 GB VRAM.

## 2. Approved Technologies

| Layer | Technology | Purpose | Phase 0 Status | Notes / Alternatives |
| :--- | :--- | :--- | :--- | :--- |
| **Frontend** | Next.js (App Router), React, TypeScript, Tailwind CSS | Responsive web UI (desktop & mobile) | **Initialized** (minimal status page) | PWA capabilities planned later |
| **Frontend PDF** | PDF.js | In-browser PDF rendering & citation highlighting | Planned (Phase 2) | — |
| **Backend** | Python, FastAPI, Uvicorn, Pydantic | REST API, validation, OpenAPI | **Initialized** (`/health`, `/api/v1/status`) | — |
| **Backend Data** | SQLAlchemy, Alembic, httpx, python-multipart | ORM, migrations, HTTP client, file uploads | Planned (Phase 1–2) | — |
| **PDF Extraction** | PyMuPDF (`fitz`) | Page-aware PDF text extraction | Planned (Phase 2) | **License Review Required:** AGPLv3 / commercial license implications for production release |
| **Chunking** | Custom Python page-aware chunker + embedding-compatible tokenizer | Deterministic page-preserving chunks | Planned (Phase 2) | — |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | CPU-first dense vector embeddings | Planned (Phase 3) | Initial selected model |
| **Local Vector DB** | FAISS | Local-private vector search | Planned (Phase 3) | — |
| **Cloud Data Platform** | **Supabase** (Auth, managed PostgreSQL + `pgvector`, private Storage, RLS) | Cloud-synced auth, metadata, vector search, and private PDF storage | Planned (Phase 8; hosted dev projects when needed) | Replaces initial Cloudflare R2 + standalone PostgreSQL plan; Docker-based Supabase local CLI is **not** used |
| **Sparse Retrieval** | `rank_bm25` + Reciprocal Rank Fusion (RRF) | Sparse & hybrid retrieval experiments | Planned (Phase 3 / Research) | — |
| **Local LLM Runtime** | Ollama | Local inference & verification | Planned (Phase 4; not installed on host) | Configurable provider interface |
| **LLM Candidates** | `qwen3:4b` (primary), `qwen3:1.7b` (fallback) | Answer generation & claim verification | **Experimental candidates** (not downloaded) | Must benchmark memory & latency on 4 GB VRAM / CPU |
| **Local Storage** | SQLite + local filesystem | Local-private metadata & PDF storage | Planned (Phase 2) | — |
| **Future Storage Alt.** | Cloudflare R2 | Documented future alternative object storage | Not an active MVP dependency | Replaced by Supabase Storage for MVP |
| **Queue / Worker** | Redis-compatible queue + Celery | Asynchronous ingestion & indexing | Deferred pending worker review | Subject to Windows compatibility review; do not assume Celery officially supports native Windows |
| **Research** | Pandas, NumPy, Jupyter, scikit-learn, Matplotlib | Experiment tracking, metrics, analysis | Planned (Phase 7) | CSV/JSON artifacts |
| **Engineering / QA** | Git, GitHub, PowerShell scripts, pytest, Playwright, Ruff, `tsc`, GitHub Actions | VCS, native setup/validation, testing, linting, CI/CD | pytest, `tsc`, ESLint, Next.js build verified | Render native Python & Static Site planned for cloud hosting |

## 3. Explicitly Prohibited / Excluded

- **No** Docker, Docker Compose, or alternative containerization platforms (permanently excluded per [ADR-001](docs/decisions/ADR-001-docker-free-development-and-deployment.md)).
- **No** Firebase or second cloud database/authentication provider (Supabase is the sole planned cloud data/auth platform per [ADR-002](docs/decisions/ADR-002-supabase-managed-cloud-platform.md)).
- **No** LangChain or LlamaIndex.
- **No** Kubernetes or unnecessary microservices.
- **No** additional databases outside SQLite (local) and Supabase PostgreSQL + pgvector (cloud).

## 4. Deferred Components

- Tesseract OCR (for scanned PDFs).
- Sentry, OpenTelemetry, and advanced production observability.
- PWA offline service-worker enhancements.

## 5. Licensing Notes

- **PyMuPDF (AGPLv3):** PyMuPDF is licensed under AGPLv3 (with commercial licensing available from Artifex). Because AGPLv3 has network copyleft obligations if distributed or offered as a SaaS network service, **a formal production-release licensing decision is required before Phase 8/9 public deployment** (either purchase a commercial license, comply with AGPLv3 source disclosure, or evaluate an Apache/MIT/BSD fallback extractor).
- **Qwen3 Models:** Apache-2.0 licensed weights (verify exact model card at download time).
- **all-MiniLM-L6-v2:** Apache-2.0 licensed.
