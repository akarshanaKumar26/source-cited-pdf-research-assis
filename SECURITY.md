# Security & Privacy Policy

This document distinguishes between **implemented controls (Phase 0)** and **planned controls (Phases 1–9)**.

## 1. Implemented Controls (Phase 0)

- **Repository Secret & Data Hygiene:** `.gitignore` excludes `.env`, secret keys, local SQLite/DB files, uploaded PDFs, model weights, embedding caches, FAISS indexes, and large experiment outputs.
- **Template Configuration Only:** `.env.example` contains placeholder development values only; no real credentials are committed.
- **Local-Only Default Exposure:** `.env.example` configures local development hosts to `127.0.0.1` and uses placeholder Supabase keys only.
- **Strict CORS Allowlist:** Backend CORS origins are configured via environment settings rather than wildcard credentials.

## 2. Planned Security & Privacy Controls (Phases 1–9)

- **Workspace Privacy Boundaries (`local_private` vs `cloud_synced`):**
  - `local_private` documents, extracted text, embeddings, prompts, answers, and conversations must remain on the user's device and never be transmitted through a hosted backend or Supabase.
  - Configured offline `local_private` workspaces must never require cloud authentication or internet connectivity.
  - Cloud synchronization requires explicit user consent and must never silently migrate `local_private` content.
- **Supabase Cloud Security & Tenant Isolation (Planned Phase 8):**
  - Row-Level Security (RLS) enabled on all exposed Supabase database tables.
  - Workspace membership and ownership checks enforcing strict tenant isolation.
  - Private Supabase Storage buckets with authorized file access and expiring signed URLs where appropriate.
  - Server-side validation of authenticated requests in FastAPI; privileged backend operations must enforce authorization independently when database access bypasses RLS.
  - Never expose `SUPABASE_SERVICE_ROLE_KEY` or secret keys in frontend/browser code.
  - Separate development and production Supabase environments when feasible.
- **File Validation & Safe PDF Processing:** Magic-byte/MIME validation, file size limits, and sandboxed/defensive PyMuPDF parsing to guard against malformed PDFs.
- **Prompt Injection Resistance:** Extracted PDF text is treated strictly as untrusted data; system prompts and structured output parsers isolate document text from control instructions.
- **Secret Management:** Production secrets managed via environment injection / Render secret store, never committed to Git.
- **Encryption in Transit & at Rest:** TLS for all cloud API/storage traffic and provider-managed encryption at rest for Supabase PostgreSQL and private storage buckets.
- **Deletion & Retention Policies:** Cascading deletion of raw PDFs, extracted chunks, vector embeddings, and conversation records when a user deletes a document or workspace.
- **External Inference Provider Disclosure & No-Training Guarantee:** Explicit user consent before external AI inference or cloud synchronization; uploaded documents must never be used for model training without explicit authorization.
