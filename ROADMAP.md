# Project Roadmap

Phase 0 is published on `main`. **Phase 1** is integrated and validated on `integration/phase1` (pending PR review and merge to `main`). **Phase 2** requires explicit supervisor approval before starting.

| Phase | Name | Scope Summary | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Repository foundation | Monorepo structure, governance/architecture docs, approved `1.0.0` contracts, minimal FastAPI & Next.js skeletons, native setup/validation scripts. | **Completed (`main`)** |
| **Phase 1** | Independent module foundations and shared contracts | Member 1 (`feature/intelligence`) & Member 2 (`feature/platform`) foundations, runtime contract validators, privacy/error boundaries, deterministic test bridge, cross-module integration tests. | **Validated on `integration/phase1` (PR pending merge to `main`)** |
| **Phase 2** | PDF ingestion and document workspace | Workspace CRUD, PDF upload/validation, PyMuPDF page extraction, normalization, page-aware chunking, SQLite/local storage, PDF.js viewer. | Pending approval |
| **Phase 3** | Embeddings and retrieval | CPU `all-MiniLM-L6-v2` embeddings, FAISS local index, `rank_bm25` sparse retrieval, Reciprocal Rank Fusion (RRF). | Pending approval |
| **Phase 4** | Answer generation and citations | Ollama provider adapter, `qwen3:4b` / `qwen3:1.7b` benchmarking, structured claim generation, deterministic `evidence_id` citation mapping. | Pending approval |
| **Phase 5** | Claim verification and abstention | Separate claim-level verification pass (`supported`, `contradicted`, `insufficient`), deterministic evidence ID validation, controlled abstention logic. | Pending approval |
| **Phase 6** | Integrated local MVP | End-to-end local-private workflow connecting frontend, backend, local runtime, and intelligence pipeline. | Pending approval |
| **Phase 7** | Research evaluation | Annotated evaluation dataset, experiment Groups A–D, metrics computation (Recall@k, citation support, unsupported-claim rate, abstention P/R, latency). | Pending approval |
| **Phase 8** | Cloud deployment and synchronization | Authenticated `cloud_synced` workspaces via Supabase (Auth, managed PostgreSQL + `pgvector`, private Storage, RLS), explicit sync consent, Render deployment. | Pending approval |
| **Phase 9** | Production hardening and release validation | Security audit, PyMuPDF licensing resolution, load/E2E testing, documentation freeze, release readiness. | Pending approval |
