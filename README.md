# Source-Cited PDF Research Assistant

> **Research Title:** *An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents*

## Overview

Source-Cited PDF Research Assistant is a two-member, research-oriented, production-capable software project with two equal objectives:

1. **Product Objective:** Build a functional, responsive, privacy-respecting PDF research assistant supporting both offline `local_private` workspaces (SQLite + FAISS + Ollama) and `cloud_synced` workspaces (Supabase Auth, managed PostgreSQL + `pgvector`, private Storage).
2. **Research Objective:** Experimentally evaluate whether claim-level evidence verification and selective answering (controlled abstention) reduce unsupported claims while preserving useful answer coverage.

This is not a generic PDF chatbot. Its core technical and research contribution is **claim-level evidence verification, deterministic source traceability, citation integrity, and controlled abstention**.

## Current Status

- **Current Phase:** Phase 0 — Shared Repository Foundation
- **Implemented:** Repository structure, governance & architecture docs, draft v1 shared contracts, minimal FastAPI backend (`/health`, `/api/v1/status`), minimal Next.js frontend status page, native PowerShell setup/validation scripts.
- **Not Yet Implemented:** Authentication, PDF ingestion, chunking, embeddings, retrieval, LLM generation, claim verification, abstention, background workers, cloud sync.

## Repository Layout

- `frontend/` — Next.js (App Router, TypeScript, Tailwind CSS) web application
- `backend/` — FastAPI application backend
- `intelligence/` — Reusable Python PDF processing, retrieval, generation, verification, and citation package
- `local_runtime/` — Local-private companion service & storage management
- `worker/` — Background job processing (Celery/Redis planned)
- `contracts/` — Versioned shared interface schemas and examples
- `research/` — Datasets, annotations, baselines, experiments, evaluation, notebooks
- `infrastructure/` — Database migrations and native/managed deployment configs
- `tests/` — Integration, end-to-end, and shared test fixtures
- `docs/` — Extended architecture, API, decision, development, and deployment docs
- `scripts/` — Setup, development, and validation scripts

## Quick Start (Phase 0)

See [HANDOVER.md](./HANDOVER.md) and [TECH_STACK.md](./TECH_STACK.md) for environment details, installed versions, and local startup commands.
