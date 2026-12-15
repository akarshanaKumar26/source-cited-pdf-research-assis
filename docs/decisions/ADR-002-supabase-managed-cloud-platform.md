# ADR-002: Supabase as the Managed Cloud Data Platform

- **Status:** Accepted (Owner-authorized amendment)
- **Date:** 2026-12-15

## 1. Context

Following the Docker-free architecture decision ([ADR-001](ADR-001-docker-free-development-and-deployment.md)), the project required a unified, zero-container managed cloud data platform for the planned `cloud_synced` workspace mode (Phase 8) that avoids requiring native PostgreSQL + `pgvector` installation on Windows developer machines.

## 2. Decision

**Supabase is selected as the sole planned managed cloud data and authentication platform** for `cloud_synced` workspaces, providing:

- Cloud authentication (Supabase Auth)
- Managed PostgreSQL
- `pgvector` vector storage and similarity search
- Private PDF object storage (Supabase Storage)
- Cloud workspace, document, and conversation metadata persistence
- Row-Level Security (RLS) access-control policies

Firebase is not selected. No second cloud database or authentication provider will be introduced.

## 3. Rationale

- **Unified Platform:** Consolidates auth, relational metadata, `pgvector`, and private file storage under one provider.
- **No Native DB Prerequisite:** Eliminates the requirement for Windows developers to install native PostgreSQL and compile/install `pgvector` locally.
- **Docker-Free Alignment:** Uses hosted Supabase development projects when cloud integration begins rather than Docker-based local Supabase stacks.
- **FastAPI & Intelligence Preserved:** Supabase does not replace FastAPI or the reusable Python `intelligence/` package; FastAPI remains the application API and orchestration layer.

## 4. Replaced Infrastructure

- Replaces the previously planned initial **Cloudflare R2** object storage integration and separately hosted PostgreSQL service.
- Cloudflare R2 remains documented as a future alternative only, not an active MVP dependency.

## 5. Local-Private Privacy Boundaries

- `local_private` workspaces remain 100% independent using SQLite, FAISS, local filesystem storage, PyMuPDF, local MiniLM embeddings, native Ollama, and the shared `intelligence/` pipeline.
- The local frontend communicates directly with the local companion service for private document processing.
- `local_private` documents, extracted text, embeddings, prompts, answers, and conversations must **never** be transmitted through a hosted backend or Supabase.
- Configured offline `local_private` workspaces must never require cloud authentication or internet connectivity.
- Cloud synchronization requires explicit user authorization; local-private content must never be silently migrated to cloud storage.

## 6. Cloud-Synced Architecture

- Hosted on Render (native Python runtime for FastAPI, Static Site for frontend where compatible) backed by Supabase (Auth, PostgreSQL + `pgvector`, private Storage).
- FastAPI continues to run the shared `intelligence/` pipeline and enforce server-side business logic.

## 7. Security Requirements (Planned Implementation)

- Row-Level Security (RLS) on all exposed Supabase tables.
- Workspace membership and ownership checks enforcing tenant isolation.
- Private storage buckets with authorized file access and expiring signed URLs where appropriate.
- Server-side validation of authenticated requests; privileged backend operations must enforce authorization independently when database access bypasses RLS.
- Never expose `SUPABASE_SERVICE_ROLE_KEY` or secret keys in browser code.
- Separate development and production Supabase environments when feasible; no real credentials in Git.
- Explicit user consent before external AI inference or cloud synchronization; secure deletion and retention procedures.

## 8. Free-Tier Development Strategy

- Use hosted Supabase free-tier development projects when cloud integration begins (Phase 8), with zero billing enabled during Phases 0–7.

## 9. Provider Limitations & Outstanding Integration Decisions

- Free-tier Supabase projects pause after inactivity and have storage/egress/compute quotas that must be monitored before production release.
- Exact Supabase Python/JS SDKs, SQLAlchemy/Alembic migration workflow against Supabase PostgreSQL, and signed-URL TTLs remain to be finalized in Phase 8.
- Redis and Celery remain deferred pending background worker architecture review.
