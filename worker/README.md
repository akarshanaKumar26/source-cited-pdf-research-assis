# Worker (`worker/`)

Native Windows-compatible single-worker background job runner for local-private PDF extraction and chunking.

## Purpose and Scope

- Defines the minimal `BackgroundJobRunner` protocol in `worker/jobs/interfaces.py`.
- Implements `LocalBackgroundJobRunner` in `worker/jobs/local_runner.py` using Python standard-library `threading.Thread`, `threading.Lock`, and `queue.Queue` (no multiprocessing, Redis, Celery, or Docker).
- Executes Member 1's canonical `IntelligenceOrchestrator.extract_and_chunk_document()` synchronously on the worker thread and persists results via `SQLiteExtractionRepository`.

## Architecture and Lifecycle

| Component | Behavior |
| :--- | :--- |
| Concurrency | Single daemon worker thread (`scpdf-local-job-worker`) |
| Queue | Bounded `queue.Queue(maxsize=16)` (configurable `max_queue_size >= 1`) |
| Deduplication | In-memory `_tracked_jobs: set[tuple[str, str]]` guarded by `self._lock` |
| `runtime_state()` | Returns `local_single_worker_unavailable`, `local_single_worker_shutting_down`, or `local_single_worker_accepting` |
| `start()` | Runs `recover_interrupted_jobs()`, starts worker thread, then runs `scan_pending_jobs()` |
| `submit_job(ws_id, job_id)` | Validates `local_private` workspace, job ownership, and `status == "pending"`; raises `409 RUNNER_NOT_ACCEPTING` or `409 JOB_QUEUE_FULL` when unable to accept |
| `scan_pending_jobs(limit=None)` | Queries pending `local_private` jobs in deterministic FIFO order (`created_at ASC, job_id ASC`) outside `self._lock` and submits up to queue capacity |
| `recover_interrupted_jobs()` | Transitions any jobs stuck in `processing` on startup to `failed` with `PROCESSING_INTERRUPTED` |
| `claim_job(ws_id, job_id)` | Atomic conditional `UPDATE ... WHERE status = 'pending'` to `processing`/`extracting`; verifies `DocumentRecord` still exists before committing |
| `shutdown(timeout_seconds=10.0)` | Marks `_shutting_down = True`, drains unstarted tuple items from the queue (leaving them durably `pending` in SQLite), sends stop sentinel, joins worker, and clears `_tracked_jobs` |

## Extraction, Persistence, and Honest Terminal State

Inside `_process_extraction_job()`:

1. Atomically claims the job via `claim_job()`; exits early if already claimed or deleted.
2. Resolves the stored PDF path via `resolve_stored_pdf_path()` (with filename and raw symlink checks).
3. Invokes `PyMuPDFExtractor` + `DeterministicTextNormalizer` + `MiniLMTokenChunker(local_files_only=True)` via `IntelligenceOrchestrator.extract_and_chunk_document()`.
4. Persists canonical pages and chunks via `SQLiteExtractionRepository.save_extraction_atomically(..., replace_existing=True)`.
5. Marks the job and document `failed` with `error_code = "INDEXING_NOT_CONFIGURED"` and message `"Extraction and chunking completed and persisted, but embedding and retrieval indexing are not configured yet."` — never marks `ready` prematurely.
6. On `IntelligenceError`, `PlatformError`, or unexpected `Exception`, marks the job `failed` with filesystem paths stripped by `_sanitize_error_message()` (`<path>`).

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest worker/tests/test_local_runner.py -v
```

## Deferred Work

- Redis and Celery remain intentionally deferred until asynchronous/distributed workloads justify them (see ADR-001 and `worker/jobs/interfaces.py`).
- Embedding, indexing, and transition to true `ready` state await Member 1 integration.
