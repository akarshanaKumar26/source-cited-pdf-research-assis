# Infrastructure (`infrastructure/`)

Infrastructure placeholder directories for database migrations and deployment configuration.

## Current Status

- **Local SQLite initialization (active):** Tables are created directly on startup by SQLAlchemy `Base.metadata.create_all(bind=engine)` inside `get_sqlite_session_factory()` (`backend/app/database/session.py`), with `PRAGMA foreign_keys=ON` enforced on every connection.
- **`infrastructure/database/migrations/`:** Contains `.gitkeep` only. Alembic migrations are **not** yet created or wired into startup (even though `alembic` is listed in environment requirements).
- **`infrastructure/deployment/`:** Contains `.gitkeep` only. No cloud deployment configs are active.

## Architectural Constraints

- **Docker-free (ADR-001):** Docker and Docker Compose are permanently excluded from development and deployment workflows.
- **Zero-cost local-private default:** All current runtime infrastructure runs natively on the user's machine (FastAPI/Uvicorn, SQLite, local filesystem PDF storage, native Next.js).
- **Supabase deferred (ADR-002):** Managed PostgreSQL + `pgvector`, Supabase Auth, and private Storage are deferred to later `cloud_synced` phases. No cloud database/auth provider is currently operational.

## Deferred Work

- Versioned SQLite/PostgreSQL schema migrations under `infrastructure/database/migrations/` before breaking schema changes or cloud integration.
- Native deployment configs (e.g., Render + Supabase) when authorized in later phases.
