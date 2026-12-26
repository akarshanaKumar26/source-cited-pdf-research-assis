# Backend (`backend/`)

FastAPI application service implementing the local-private platform APIs for the Source-Cited PDF Research Assistant.

> **Historical context:** For Phase 1 cross-module integration notes, see [docs/PHASE1_INTEGRATION.md](./docs/PHASE1_INTEGRATION.md).

## Purpose and Scope

- Serves local-private REST APIs under `/api/v1` and liveness check `/health`.
- Owns local session authentication, workspace isolation, PDF validation/storage, SQLite metadata and extraction persistence, processing-job lifecycle, and conversation persistence.
- Delegates PDF text extraction, normalization, and chunking to `intelligence/` via the background runner in [worker/README.md](../worker/README.md).
- Does **not** enable cloud sync, cloud auth, embeddings, retrieval, LLM inference, claim verification, or evidence authorization yet.

## Startup and Lifespan

Entry point: `backend/app/main.py` (`create_app()`, `app`, `lifespan()`).

1. Loads `Settings` (`backend/app/core/config.py`) and configures logging.
2. Initializes `CORSMiddleware` (explicit origins, `allow_credentials=False`, methods `GET`, `POST`, `PATCH`, `DELETE`, `OPTIONS`) and `HostAndOriginMiddleware` (`backend/app/core/security.py`).
3. On lifespan startup: initializes SQLite via `get_sqlite_session_factory()`, starts `LocalBackgroundJobRunner` (`runner.start()` — recovers interrupted `processing` jobs and scans durable `pending` jobs), and stores it on `app.state.job_runner`.
4. On lifespan shutdown: stops `LocalBackgroundJobRunner` (`timeout_seconds=10.0`), disposes all SQLite engines (`dispose_all_sqlite_engines()`), and clears the in-memory `LocalSessionStore`.

## Environment Configuration

Verified from `Settings` in `backend/app/core/config.py` (reads `.env` if present, ignores extra keys):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_NAME` | `"Source-Cited PDF Research Assistant"` | Service name |
| `APP_ENV` | `"development"` | Environment (`production` blocks `deterministic_test`; `testserver` Host is permitted only when `APP_ENV` is `test`/`testing` or `PYTEST_CURRENT_TEST` is set) |
| `APP_PHASE` | `"Phase 2-D-2: Workspace Conversations, PDF Viewer & Local-Private APIs"` | Reported in `/api/v1/status` |
| `APP_VERSION` | `"0.1.0"` | API version |
| `LOG_LEVEL` | `"INFO"` | Python logging level |
| `BACKEND_HOST` | `"127.0.0.1"` | Bind host |
| `BACKEND_PORT` | `8000` | Bind port |
| `CORS_ORIGINS` | `"http://localhost:3000,http://127.0.0.1:3000"` | Comma-separated allowed browser origins |
| `DEFAULT_PRIVACY_MODE` | `"local_private"` | Default workspace privacy mode |
| `RUNTIME_MODE` | `"local_private"` | Runtime mode (`local_private` / `cloud_synced`) |
| `LOCAL_RUNTIME_URL` | `"http://127.0.0.1:8000"` | Local runtime URL |
| `CLOUD_API_BASE_URL` | `None` | Deferred cloud API URL |
| `LOCAL_STORAGE_DIR` | `"./local_data/storage"` | Root directory for workspace PDF storage |
| `LOCAL_SQLITE_PATH` | `"./local_data/metadata.db"` | Local SQLite metadata database path |
| `LOCAL_SESSION_TTL_SECONDS` | `3600` | Ephemeral local session token TTL |
| `MAX_UPLOAD_SIZE_BYTES` | `26214400` (25 MiB) | Maximum uploaded PDF size |
| `INTELLIGENCE_PROVIDER_MODE` | `"disabled"` | `disabled`, `deterministic_test` (non-prod only), or `intelligence_package` |

## Authentication, Authorization, and Isolation

- **Host/Origin protection:** `HostAndOriginMiddleware` (`backend/app/core/security.py`) validates every request's `Host` against loopback hosts (`127.0.0.1`, `localhost`, `::1`; `testserver` only in `test`/`testing` or pytest) and validates `Origin` on `POST`/`PUT`/`PATCH`/`DELETE` requests (`403 UNTRUSTED_HOST` / `UNTRUSTED_ORIGIN`).
- **Local session auth:** Protected routers require `Depends(require_local_session)` with Bearer tokens issued by `POST /api/v1/auth/local-session`. Tokens are stored in memory only and cleared on shutdown.
- **Workspace privacy boundary:** `_require_local_workspace()` rejects `cloud_synced` workspaces with `403 CLOUD_SYNC_NOT_ENABLED`. Cross-workspace resource lookups return `404`.

## API Surface (Verified)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Liveness check (`status`, `service`, `version`) |
| `GET /api/v1/status` | Honest capability matrix and live `background_processing` runner state |
| `POST /api/v1/auth/local-session` | Issue ephemeral local Bearer session token |
| `POST / GET /api/v1/workspaces` | Create / list workspaces |
| `GET / PATCH /api/v1/workspaces/{workspace_id}` | Retrieve / update workspace |
| `POST /api/v1/workspaces/{workspace_id}/documents` | Upload PDF (`201`), store atomically, commit `pending` job, dispatch to runner |
| `GET /api/v1/workspaces/{workspace_id}/documents` | List workspace documents |
| `GET /api/v1/workspaces/{workspace_id}/documents/{document_id}` | Get document metadata |
| `GET /api/v1/workspaces/{workspace_id}/documents/{document_id}/content` | Stream PDF inline (`no-store`, `nosniff`, no internal paths) |
| `DELETE /api/v1/workspaces/{workspace_id}/documents/{document_id}` | Delete document (`204`); blocked with `409 DOCUMENT_PROCESSING_ACTIVE` if any job is `pending` or `processing` |
| `GET /api/v1/workspaces/{workspace_id}/jobs/{job_id}` | Retrieve processing job status |
| `PATCH /api/v1/workspaces/{workspace_id}/jobs/{job_id}` | Manual job transition (`test`/`testing` environments only; `403 JOB_TRANSITION_FORBIDDEN` otherwise) |
| `POST / GET /api/v1/workspaces/{workspace_id}/conversations` | Create / list conversations |
| `GET / DELETE /api/v1/workspaces/{workspace_id}/conversations/{conversation_id}` | Retrieve / delete conversation |
| `POST /api/v1/workspaces/{workspace_id}/conversations/{conversation_id}/messages` | Submit question / persist message |

## Storage, Deletion, and SQLite Persistence

- **PDF storage (`backend/app/storage/local_pdf_storage.py`):**
  - Validates MIME (`application/pdf` or `application/octet-stream`), `.pdf` extension, `%PDF-` magic bytes, non-empty upload, and `max_upload_size_bytes`.
  - Streams to a temporary `.part` file and finalizes via atomic no-overwrite `os.link()`.
  - Shared `_validate_stored_filename()` rejects empty names, `/`, `\`, `..`, `\x00`, and non-`.pdf` references (`422 INVALID_DOCUMENT_REFERENCE`).
  - All four `resolve_workspace_storage_root()` (`backend/app/database/session.py`), `resolve_workspace_documents_dir()`, `resolve_stored_pdf_path()`, and `delete_stored_pdf()` check raw paths with `.is_symlink()` **before** calling `.resolve()` (`422 SYMLINK_ESCAPE_DETECTED`), then enforce containment (`is_relative_to`).
- **Secure document deletion (`SQLiteDocumentService.delete_document()`):**
  - Acquires SQLite write lock (`BEGIN IMMEDIATE`) before checking workspace, document existence, and active jobs (`pending` or `processing` → `409 DOCUMENT_PROCESSING_ACTIVE`).
  - Deletes `DocumentRecord` with `PRAGMA foreign_keys=ON` cascading `processing_jobs`, `extracted_pages`, and `text_chunks`.
  - Rolls back on any DB error without touching disk (`500 DOCUMENT_DELETE_FAILED` on unexpected errors, sanitized).
  - Removes the PDF via `delete_stored_pdf()` (`missing_ok=True`) **after** DB commit; post-commit `(PlatformError, OSError)` failures still return `204` and log a sanitized warning without absolute paths.
- **Extraction persistence (`backend/app/models/extraction.py`, `backend/app/repositories/extraction_repository.py`):**
  - Tables `extracted_pages` (`ExtractedPageRecord`) and `text_chunks` (`TextChunkRecord`) scoped by `(workspace_id, document_id, document_version)`.
  - Enforces uniqueness (`(workspace_id, document_id, document_version, page_number)` for pages; `chunk_id` and `(page_number, chunk_index)` for chunks) and check constraints (`document_version >= 1`, `page_number >= 1`, `char_count >= 0`, `chunk_index >= 0`, `token_count >= 0`, `char_end >= char_start`).
  - `save_extraction_atomically()` verifies the workspace (`local_private`) and document still exist before replacing/inserting rows, preventing orphaned extraction data after deletion.

## Development and Validation (Python 3.12.10)

Run from repository root with the Python `3.12.10` virtual environment (`.venv`) and offline Hugging Face cache:

```powershell
$env:HF_HOME = "$env:LOCALAPPDATA\hf-cache-source-cited"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check backend worker local_runtime intelligence research tests
.\.venv\Scripts\python.exe -m pytest backend/tests intelligence/tests local_runtime/tests worker/tests tests/integration -q
```

Start locally (native, Docker-free):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Point-in-Time Smoke Test Record (Milestone 7 Stage 1)

On a single isolated smoke test using `tempfile.TemporaryDirectory()` outside the repo, a **synthetic 2-page PDF** generated with PyMuPDF, `APP_ENV=test`, and `HF_HUB_OFFLINE=1` with the cached `sentence-transformers/all-MiniLM-L6-v2` tokenizer:

- FastAPI lifespan started `LocalBackgroundJobRunner` (`local_single_worker_accepting`).
- HTTP upload (`POST /api/v1/workspaces/{ws_id}/documents`) returned `201` with `pending` job.
- Real extraction (`pymupdf 1.28.2`) and offline MiniLM chunking persisted `2` pages and `2` unique chunks (`chk_<doc_id>_v1_p1_0`, `chk_<doc_id>_v1_p2_0`) with `page_count = 2`.
- Job reached its honest terminal state: `status = "failed"`, `stage = "failed"`, `error_code = "INDEXING_NOT_CONFIGURED"` (did **not** prematurely become `ready`).
- Re-running `scan_pending_jobs()` and `submit_job()` created no duplicates.

This record is a **previously observed point-in-time validation**, not a permanent guarantee or production-scale benchmark.

## Known Limitations

- Embedding, vector/retrieval indexing, LLM inference, claim verification, and evidence authorization are not yet implemented; processed documents honestly terminate with `INDEXING_NOT_CONFIGURED`.
- `delete_stored_pdf()` calls `resolve_workspace_documents_dir()`, which calls `mkdir(parents=True, exist_ok=True)` even if the target directory/file is already missing.
- Standard path-based TOCTOU window exists between `.is_symlink()` and `target_path.unlink(missing_ok=True)`.
- Post-commit PDF unlink failure leaves an orphan file on disk until reconciled (DB deletion remains committed).
- Offline MiniLM tokenizer cache provisioning is required for real extraction without network access.
