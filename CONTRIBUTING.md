# Contributing Guide

## 1. Team Roles & Directory Ownership

This is a two-member research-oriented software engineering project. Each member works independently within their assigned ownership boundaries.

| Role | Primary Branch | Owned Directories | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Member 1 — Intelligence & Research Engineering** | `feature/intelligence` | `intelligence/`, `research/` | PDF extraction, normalization, page-aware chunking, embeddings, dense/sparse/hybrid retrieval, model-provider adapters, answer generation, claim-level evidence verification, abstention, citation construction/validation, datasets, baselines, evaluation metrics, intelligence tests. |
| **Member 2 — Product & Platform Engineering** | `feature/platform` | `frontend/`, `backend/`, `local_runtime/`, `worker/`, `infrastructure/` | Responsive UI, PDF.js viewer, FastAPI REST APIs, database/migrations, auth/authz, workspace management, document lifecycle, local/cloud storage, background jobs, local runtime integration, sync, security, deployment, product tests. |

### Shared Protected Areas

The following areas are shared and protected. Changes require coordination between both members and supervisor approval:

- `contracts/`
- `tests/integration/`
- `tests/end_to_end/`
- Root architecture documentation (`PROJECT_SCOPE.md`, `ARCHITECTURE.md`, `TECH_STACK.md`, `ROADMAP.md`, `SECURITY.md`, `CONTRIBUTING.md`, `AGENTS.md`)
- Shared dependency configuration
- `.github/` CI configuration
- `scripts/setup/` and shared validation scripts

## 2. Branching & Git Workflow

- `main`: Protected integration branch. Only complete, tested, and supervisor-approved phase milestones are merged into `main`. No unfinished features may be merged into `main`.
- `feature/intelligence`: Member 1 development branch (created only after Phase 0 `main` foundation is approved).
- `feature/platform`: Member 2 development branch (created only after Phase 0 `main` foundation is approved).
- Never force-push to `main` or shared branches.
- Always fetch and inspect remote changes before integrating.

## 3. Commit Conventions

Use Conventional Commits:

- `feat:` — New feature
- `fix:` — Bug fix
- `docs:` — Documentation changes
- `test:` — Adding or updating tests
- `refactor:` — Code restructuring without behavior change
- `chore:` — Maintenance, repository setup, config
- `build:` — Build system or dependency changes
- `ci:` — CI/CD workflow changes

## 4. Pull Request & Integration Procedure

1. Ensure all unit tests, type checks, and linters pass locally.
2. Verify no secrets, PDFs, model weights, or database files are staged.
3. Reference the active phase and any affected shared contracts in the PR description.
4. Both members participate in integration testing (`tests/integration/`, `tests/end_to_end/`), research annotation, and final system validation.

## 5. Shared Contract Approval Procedure

1. Propose contract schema or example updates in `contracts/` via a dedicated PR or documented proposal.
2. Increment contract version if breaking changes are introduced.
3. Obtain sign-off from both Member 1 and Member 2 before updating dependent modules.

## 6. Dependency Change Procedure

- Do not add dependencies (especially heavy AI frameworks or paid services) without documented justification and supervisor approval.
- Record the exact version and license implications (e.g., AGPL, MIT, Apache-2.0) in `TECH_STACK.md`.

## 7. Testing & Research Reproducibility Requirements

- **Code & Contracts**: Backend and contract integration tests via `pytest`, frontend type checking via `tsc --noEmit` and build via `npm run build`, linting via `ruff` and ESLint.
- **Architecture Constraints**: Development uses native runtimes (no Docker / Docker Compose). Cloud-mode features target Supabase (Auth, PostgreSQL + `pgvector`, private Storage, RLS) without Docker-based local Supabase stacks.
- **Research**: All experiment runs (Groups A–D) must log exact model versions, prompt templates, retrieval parameters (`k`, fusion weights), and random seeds so results are reproducible. Never fabricate or cherry-pick results.

## 8. CODEOWNERS Status

`CODEOWNERS` is currently **pending configuration** until actual GitHub usernames for Member 1 and Member 2 are confirmed. Do not invent usernames. See `.github/CODEOWNERS` for the intended ownership mapping.

## 9. Definition of Done

A task or phase is complete only when:

1. Implementation stays within authorized phase scope and ownership boundaries.
2. Relevant automated tests pass without skipped or relaxed assertions.
3. Documentation (`HANDOVER.md`, contracts, etc.) reflects actual verified state.
4. No secrets, large binaries, or untracked temporary artifacts remain.
