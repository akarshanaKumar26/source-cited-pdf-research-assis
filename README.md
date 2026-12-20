# Source-Cited PDF Research Assistant

> **Research Title:** *An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents*

## Overview

Source-Cited PDF Research Assistant is a two-member, research-oriented, production-capable software project with two equal objectives:

1. **Product Objective:** Build a functional, responsive, privacy-respecting PDF research assistant supporting both offline `local_private` workspaces (SQLite + FAISS + Ollama) and `cloud_synced` workspaces (Supabase Auth, managed PostgreSQL + `pgvector`, private Storage).
2. **Research Objective:** Experimentally evaluate whether claim-level evidence verification and selective answering (controlled abstention) reduce unsupported claims while preserving useful answer coverage.

This is not a generic PDF chatbot. Its core technical and research contribution is **claim-level evidence verification, deterministic source traceability, citation integrity, and controlled abstention**.

## Current Status

- **Current Phase:** Phase 1 — Integrated Platform & Intelligence Foundation (**Validated on `integration/phase1`; pending PR review & merge to `main`**)
- **Implemented:** Monorepo structure, `1.0.0` shared contracts, FastAPI backend foundation (`/health`, `/api/v1/status`, `/api/v1/runtime/boundary`, `/api/v1/questions/validate`, `/api/v1/questions/preview`, `/api/v1/privacy/validate-routing`), Next.js App Router frontend status/boundary UI, `intelligence/` typed interfaces & contract validators, `local_runtime/` & `worker/` boundary foundations, `research/` experiment config, and test-only deterministic adapters (`CrossModuleDeterministicBridge`, `DeterministicTestIntelligenceAdapter`, `intelligence.testing`).
- **Not Yet Implemented:** Real PDF extraction, file uploads, SQLite/Supabase persistence, production authentication & RLS, embeddings, vector/BM25 retrieval, Ollama/cloud LLM inference, real claim verification, OCR, and background job execution.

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

## Quick Start (Phase 1 Integration)

See [HANDOVER.md](./HANDOVER.md), [TECH_STACK.md](./TECH_STACK.md), and [docs/architecture/PHASE1_INTEGRATION_REPORT.md](./docs/architecture/PHASE1_INTEGRATION_REPORT.md) for Python `3.12.10` environment setup, local startup commands, and validation instructions.
