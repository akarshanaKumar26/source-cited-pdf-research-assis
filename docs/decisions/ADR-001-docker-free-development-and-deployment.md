# ADR-001: Docker-Free Development and Deployment Architecture

- **Status:** Accepted (Owner-authorized amendment during Phase 0)
- **Date:** 2026-12-15

## 1. Context

The initial Phase 0 draft included `docker-compose.yml` and `infrastructure/docker/` for local PostgreSQL + `pgvector` and optional Redis services. Inspection of the target Windows development machines (an HP Victus with 24 GB RAM / GTX 1650 4 GB VRAM and a ThinkPad with 8 GB RAM) confirmed that Docker is not installed, adds unnecessary memory and virtualization overhead on Windows, and is not required for either local development or the planned managed cloud deployment.

## 2. Decision

**Docker and Docker Compose are permanently excluded from this project's planned development and deployment architecture.** No alternative container platform will be introduced as a replacement.

## 3. Rationale

- **Hardware Efficiency:** Preserves host RAM on the 8 GB ThinkPad and 24 GB HP Victus without Hyper-V/WSL2 container VM overhead.
- **Workflow Simplicity:** Both team members develop natively on Windows using standard Python virtual environments, Node.js/npm, and PowerShell scripts.
- **Managed Cloud Alignment:** Production deployment targets native managed PaaS services rather than self-managed container clusters.

## 4. Native Development Approach

- **Frontend:** Next.js, React, TypeScript, and Tailwind CSS via native Node.js and `npm`.
- **Backend:** FastAPI via a Python virtual environment (`.venv`) and Uvicorn.
- **Local-Private Mode:** SQLite, FAISS, local filesystem storage, and native Ollama installation.
- **Integrated / Cloud-Mode Local Testing:** Native PostgreSQL installation with a compatible native `pgvector` extension.
- **Automation:** Native PowerShell setup and validation scripts (`scripts/setup/`, `scripts/validation/`) and Git/GitHub.

## 5. Production Deployment Approach

- **Backend API:** Render native Python runtime for FastAPI.
- **Frontend:** Render Static Site where compatible with the Next.js frontend architecture.
- **Database:** Managed PostgreSQL with `pgvector` support.
- **Object Storage:** Cloudflare R2 for original PDF storage (`cloud_synced` workspaces).
- **Queue & Worker:** Managed Redis-compatible service (when required) and native Python background worker runtime.
- **AI Inference & CI:** Configurable cloud AI inference provider and GitHub Actions for continuous integration.

## 6. Benefits

- Zero container runtime prerequisite on Windows developer laptops.
- Faster local startup and lower idle memory footprint.
- Simpler onboarding and fewer platform-specific virtualization issues.

## 7. Trade-offs

- Developers must install native runtimes (Python, Node.js, and—when needed for cloud-mode DB work—native PostgreSQL + `pgvector`) directly on their host OS.
- Minor OS-level differences between Windows development and Linux PaaS production must be verified in CI (GitHub Actions).

## 8. Outstanding Compatibility Requirements

- **Native PostgreSQL & `pgvector`:** Native Windows installation compatibility must be verified before database implementation begins.
- **Background Worker Runtime:** Redis and Celery remain planned technologies, subject to Windows compatibility review; do not assume Celery officially supports native Windows operation.
