# Security & Privacy Policy

This document distinguishes between **implemented controls (Phase 0)** and **planned controls (Phases 1–9)**.

## 1. Implemented Controls (Phase 0)

- **Repository Secret & Data Hygiene:** `.gitignore` excludes `.env`, secret keys, local SQLite/DB files, uploaded PDFs, model weights, embedding caches, FAISS indexes, and large experiment outputs.
- **Template Configuration Only:** `.env.example` contains placeholder development values only; no real credentials are committed.
- **Local-Only Default Exposure:** `.env.example` configures development backend, PostgreSQL, and Redis hosts to bind to `127.0.0.1` only.
- **Strict CORS Allowlist:** Backend CORS origins are configured via environment settings rather than wildcard credentials.

## 2. Planned Security & Privacy Controls (Phases 1–9)

- **Workspace Privacy Boundaries (`local_private` vs `cloud_synced`):**
  - `local_private` documents must remain on the user's device and never be silently uploaded or sent to external cloud inference providers.
  - Cloud synchronization requires explicit user consent.
- **Tenant Isolation & Ownership Checks:** Every workspace, document, chunk, and conversation query in `cloud_synced` mode will enforce authenticated user/tenant ownership checks.
- **Secure Authentication:** Password hashing / token-based authentication for cloud workspaces (Phase 8).
- **File Validation & Safe PDF Processing:** Magic-byte/MIME validation, file size limits, and sandboxed/defensive PyMuPDF parsing to guard against malformed PDFs.
- **Prompt Injection Resistance:** Extracted PDF text is treated strictly as untrusted data; system prompts and structured output parsers isolate document text from control instructions.
- **Secret Management:** Production secrets managed via environment injection / Render secret store, never committed to Git.
- **Encryption in Transit & at Rest:** TLS for all cloud API/storage traffic and provider-managed encryption at rest for PostgreSQL and Cloudflare R2.
- **Deletion & Retention Policies:** Cascading deletion of raw PDFs, extracted chunks, and vector embeddings when a user deletes a document or workspace.
- **External Inference Provider Disclosure & No-Training Guarantee:** If an external inference provider is configured in `cloud_synced` mode, users must be clearly informed, and uploaded documents must never be used for model training without explicit authorization.
