"""Native Windows single-worker background job runner (no multiprocessing/Redis/Celery/Docker)."""

import asyncio
import logging
import queue
import re
import threading
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    ValidationPlatformError,
)
from backend.app.database.session import validate_workspace_id
from backend.app.models.document import DocumentRecord, ProcessingJobRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.contracts import (
    DocumentProcessingState,
    ErrorResponse,
    ProcessingJob,
    ProcessingStage,
)
from backend.app.services.index_manager import WorkspaceIndexManager
from backend.app.storage.local_pdf_storage import resolve_stored_pdf_path
from intelligence.pipeline.errors import IntelligenceError

logger = logging.getLogger(__name__)

ExtractionCallable = Callable[[Path, str, int], tuple[Sequence[Any], Sequence[Any]]]

_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_POSIX_PATH_RE = re.compile(r"/(?:[^\s/'\"]+/)+[^\s/'\"]+")

INDEXING_NOT_CONFIGURED_CODE = "INDEXING_NOT_CONFIGURED"
INDEXING_NOT_CONFIGURED_MESSAGE = (
    "Extraction and chunking completed and persisted, but embedding and retrieval indexing "
    "are not configured yet."
)
INTERRUPTED_ERROR_CODE = "PROCESSING_INTERRUPTED"
INTERRUPTED_ERROR_MESSAGE = "Processing was interrupted before completion."


def _sanitize_error_message(message: str, fallback: str) -> str:
    """Strip filesystem paths so internal storage locations never leak into job errors."""
    cleaned = message.strip()
    if not cleaned:
        return fallback
    cleaned = _WINDOWS_PATH_RE.sub("<path>", cleaned)
    cleaned = _POSIX_PATH_RE.sub("<path>", cleaned)
    return cleaned[:500]


def _to_processing_job(record: ProcessingJobRecord) -> ProcessingJob:
    error_obj: ErrorResponse | None = None
    if record.error_code and record.error_message:
        error_obj = ErrorResponse(
            error_code=record.error_code,
            message=record.error_message,
            retryable=False,
        )
    status: DocumentProcessingState = record.status  # type: ignore[assignment]
    stage: ProcessingStage = record.stage  # type: ignore[assignment]
    return ProcessingJob(
        job_id=record.job_id,
        document_id=record.document_id,
        document_version=record.document_version,
        workspace_id=record.workspace_id,
        status=status,
        stage=stage,
        error=error_obj,
        created_at=record.created_at,
        started_at=record.started_at,
        completed_at=record.completed_at,
    )


def _default_extract_and_chunk(
    pdf_path: Path,
    document_id: str,
    document_version: int,
) -> tuple[Sequence[Any], Sequence[Any]]:
    """Invoke Member 1's canonical Phase 2 extraction and chunking orchestrator (offline)."""
    from intelligence.chunking.token_chunker import MiniLMTokenChunker
    from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
    from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
    from intelligence.preprocessing.normalizer import DeterministicTextNormalizer

    orchestrator = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(local_files_only=True),
    )
    return orchestrator.extract_and_chunk_document(pdf_path, document_id, document_version)


class LocalBackgroundJobRunner:
    """Single-worker thread-based BackgroundJobRunner with durable SQLite claiming & recovery."""

    runner_name: str = "local_single_worker"

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        storage_root: str,
        extraction_repo: SQLiteExtractionRepository | None = None,
        extraction_fn: ExtractionCallable | None = None,
        index_manager: WorkspaceIndexManager | None = None,
        max_queue_size: int = 16,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1.")
        self._session_factory = session_factory
        self._storage_root = storage_root
        self._extraction_repo = extraction_repo or SQLiteExtractionRepository(session_factory)
        self._extraction_fn = extraction_fn
        self._index_manager = index_manager
        self._queue: queue.Queue[tuple[str, ...] | Callable[[], Any] | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._lock = threading.Lock()
        self._tracked_jobs: set[tuple[str, str]] = set()
        self._running = False
        self._shutting_down = False
        self._worker_thread: threading.Thread | None = None

    def _get_extraction_fn(self) -> ExtractionCallable:
        if self._extraction_fn is None:
            self._extraction_fn = _default_extract_and_chunk
        return self._extraction_fn

    def runtime_state(self) -> str:
        """Return the live synchronized state of the local background runner."""
        with self._lock:
            if not self._running:
                return "local_single_worker_unavailable"
            if self._shutting_down:
                return "local_single_worker_shutting_down"
            return "local_single_worker_accepting"

    def start(self) -> int:
        """Start the single worker thread, recover interrupted jobs, and scan pending jobs."""
        recovered = self.recover_interrupted_jobs()
        started_new = False
        with self._lock:
            if self._running:
                return recovered
            self._shutting_down = False
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="scpdf-local-job-worker",
                daemon=True,
            )
            self._worker_thread.start()
            started_new = True
        if started_new:
            try:
                self.scan_pending_jobs()
            except Exception:
                logger.exception("Pending-job scan failed during runner startup.")
        return recovered

    def scan_pending_jobs(self, limit: int | None = None) -> int:
        """Discover pending local_private jobs in FIFO order and submit up to queue capacity."""
        if limit is not None and limit <= 0:
            return 0
        with self._lock:
            if not self._running or self._shutting_down:
                return 0
            tracked_snapshot = set(self._tracked_jobs)

        # Query SQLite outside self._lock to avoid blocking concurrent submit/shutdown calls.
        with self._session_factory() as session:
            stmt = (
                select(ProcessingJobRecord.workspace_id, ProcessingJobRecord.job_id)
                .join(
                    WorkspaceRecord,
                    WorkspaceRecord.workspace_id == ProcessingJobRecord.workspace_id,
                )
                .where(
                    ProcessingJobRecord.status == "pending",
                    WorkspaceRecord.privacy_mode == "local_private",
                )
                .order_by(
                    ProcessingJobRecord.created_at.asc(),
                    ProcessingJobRecord.job_id.asc(),
                )
            )
            if limit is not None:
                stmt = stmt.limit(limit)
            candidates = list(session.execute(stmt).all())

        enqueued = 0
        for workspace_id, job_id in candidates:
            if (workspace_id, job_id) in tracked_snapshot:
                continue
            try:
                if self.submit_job(workspace_id, job_id):
                    enqueued += 1
            except ConflictPlatformError as exc:
                if exc.error_code in {"JOB_QUEUE_FULL", "RUNNER_NOT_ACCEPTING"}:
                    break
                logger.warning("Pending job %s deferred (%s).", job_id, exc.error_code)
            except PlatformError as exc:
                logger.warning("Pending job %s skipped during scan (%s).", job_id, exc.error_code)
        return enqueued

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs stuck in 'processing' as failed (PROCESSING_INTERRUPTED) on startup."""
        now = datetime.now(UTC)
        with self._session_factory() as session:
            interrupted = session.scalars(
                select(ProcessingJobRecord).where(ProcessingJobRecord.status == "processing")
            ).all()
            if not interrupted:
                return 0
            for job in interrupted:
                job.status = "failed"
                job.stage = "failed"
                job.error_code = INTERRUPTED_ERROR_CODE
                job.error_message = INTERRUPTED_ERROR_MESSAGE
                job.completed_at = now
                doc = session.get(DocumentRecord, job.document_id)
                if doc is not None and doc.workspace_id == job.workspace_id:
                    doc.processing_state = "failed"
                    doc.error_message = INTERRUPTED_ERROR_MESSAGE
                    doc.updated_at = now
            session.commit()
            return len(interrupted)

    def submit_job(self, workspace_id: str, job_id: str) -> bool:
        """Validate ownership and enqueue a durable pending job without duplicating work."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            ws = session.get(WorkspaceRecord, safe_ws_id)
            if ws is None or ws.privacy_mode != "local_private":
                raise ValidationPlatformError(
                    "Workspace is missing or not local_private.",
                    error_code="INVALID_WORKSPACE",
                    status_code=422,
                )
            job = session.get(ProcessingJobRecord, job_id)
            if job is None or job.workspace_id != ws.workspace_id:
                raise NotFoundPlatformError(
                    "Processing job not found in workspace.",
                    error_code="JOB_NOT_FOUND",
                )
            if job.status != "pending":
                return False

        key = (safe_ws_id, job_id)
        with self._lock:
            if not self._running or self._shutting_down:
                raise ConflictPlatformError(
                    "Background job runner is not accepting new work.",
                    error_code="RUNNER_NOT_ACCEPTING",
                )
            if key in self._tracked_jobs:
                return False
            try:
                self._queue.put_nowait(key)
            except queue.Full as exc:
                raise ConflictPlatformError(
                    "Background processing queue is full.",
                    error_code="JOB_QUEUE_FULL",
                ) from exc
            self._tracked_jobs.add(key)
        return True

    async def enqueue(
        self,
        job: ProcessingJob,
        task: Callable[[], Awaitable[ProcessingJob]],
    ) -> ProcessingJob:
        """BackgroundJobRunner Protocol hook: run a task via the single worker thread."""
        loop = asyncio.get_running_loop()
        result_future: asyncio.Future[ProcessingJob] = loop.create_future()

        def _execute() -> None:
            try:
                res = asyncio.run(task())
                loop.call_soon_threadsafe(result_future.set_result, res)
            except Exception as exc:  # noqa: BLE001 - forward task failure to awaiting caller
                loop.call_soon_threadsafe(result_future.set_exception, exc)

        with self._lock:
            if not self._running or self._shutting_down:
                raise ConflictPlatformError(
                    "Background job runner is not accepting new work.",
                    error_code="RUNNER_NOT_ACCEPTING",
                )
            try:
                self._queue.put_nowait(_execute)
            except queue.Full as exc:
                raise ConflictPlatformError(
                    "Background processing queue is full.",
                    error_code="JOB_QUEUE_FULL",
                ) from exc
        return await result_future

    async def get_status(self, workspace_id: str, job_id: str) -> ProcessingJob | None:
        """Return the latest persisted ProcessingJob scoped to workspace_id."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            record = session.get(ProcessingJobRecord, job_id)
            if record is None or record.workspace_id != safe_ws_id:
                return None
            return _to_processing_job(record)

    def claim_job(self, workspace_id: str, job_id: str) -> tuple[str, int, str] | None:
        """Atomically transition a pending job to processing/extracting; return doc tuple or None."""
        now = datetime.now(UTC)
        with self._session_factory() as session:
            result = session.execute(
                update(ProcessingJobRecord)
                .where(
                    ProcessingJobRecord.job_id == job_id,
                    ProcessingJobRecord.workspace_id == workspace_id,
                    ProcessingJobRecord.status == "pending",
                )
                .values(status="processing", stage="extracting", started_at=now)
            )
            if result.rowcount != 1:
                session.rollback()
                return None
            job = session.get(ProcessingJobRecord, job_id)
            if job is None:
                session.rollback()
                return None
            doc = session.get(DocumentRecord, job.document_id)
            if doc is None or doc.workspace_id != workspace_id:
                session.rollback()
                return None
            doc.processing_state = "processing"
            doc.error_message = None
            doc.updated_at = now
            doc_info = (doc.document_id, doc.document_version, doc.stored_filename)
            session.commit()
            return doc_info

    def _update_job_stage(self, workspace_id: str, job_id: str, stage: ProcessingStage) -> None:
        with self._session_factory() as session:
            job = session.get(ProcessingJobRecord, job_id)
            if job is not None and job.workspace_id == workspace_id and job.status == "processing":
                job.stage = stage
                session.commit()

    def _mark_job_ready(
        self,
        workspace_id: str,
        job_id: str,
        document_id: str,
        document_version: int,
    ) -> bool:
        """Atomically recheck SQLite state and hold index validity across readiness commit."""
        now = datetime.now(UTC)
        with self._session_factory() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            job = session.get(ProcessingJobRecord, job_id)
            doc = session.get(DocumentRecord, document_id)
            if (
                job is None
                or job.workspace_id != workspace_id
                or job.status != "processing"
                or doc is None
                or doc.workspace_id != workspace_id
                or doc.document_version != document_version
                or self._index_manager is None
            ):
                session.rollback()
                return False

            with self._index_manager.hold_document_validity(
                workspace_id,
                document_id,
                document_version,
            ) as valid:
                if not valid:
                    session.rollback()
                    return False
                job.status = "ready"
                job.stage = "completed"
                job.error_code = None
                job.error_message = None
                job.completed_at = now
                doc.processing_state = "ready"
                doc.error_message = None
                doc.updated_at = now
                session.commit()
                return True

    def _mark_job_failed(
        self,
        workspace_id: str,
        job_id: str,
        document_id: str | None,
        error_code: str,
        error_message: str,
    ) -> None:
        now = datetime.now(UTC)
        safe_message = _sanitize_error_message(error_message, "PDF processing failed.")
        with self._session_factory() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            job = session.get(ProcessingJobRecord, job_id)
            if job is not None and job.workspace_id == workspace_id:
                if job.status == "ready":
                    session.rollback()
                    return
                job.status = "failed"
                job.stage = "failed"
                job.error_code = error_code[:64]
                job.error_message = safe_message
                job.completed_at = now
            if document_id is not None:
                doc = session.get(DocumentRecord, document_id)
                if doc is not None and doc.workspace_id == workspace_id:
                    if doc.processing_state == "ready":
                        session.rollback()
                        return
                    doc.processing_state = "failed"
                    doc.error_message = safe_message
                    doc.updated_at = now
            session.commit()

    def _process_extraction_job(self, workspace_id: str, job_id: str) -> None:
        claimed = self.claim_job(workspace_id, job_id)
        if claimed is None:
            return
        document_id, document_version, stored_filename = claimed
        try:
            pdf_path = resolve_stored_pdf_path(
                self._storage_root,
                workspace_id,
                stored_filename,
            )
            pages, chunks = self._get_extraction_fn()(
                pdf_path,
                document_id,
                document_version,
            )
            self._extraction_repo.save_extraction_atomically(
                workspace_id=workspace_id,
                document_id=document_id,
                document_version=document_version,
                pages=pages,
                chunks=chunks,
                replace_existing=True,
            )
            if self._index_manager is None or not self._index_manager.is_available():
                # Honest lifecycle outcome: extraction & chunking are persisted, but embedding and
                # retrieval indexing are not configured yet. Never mark 'ready' prematurely.
                self._mark_job_failed(
                    workspace_id,
                    job_id,
                    document_id,
                    INDEXING_NOT_CONFIGURED_CODE,
                    INDEXING_NOT_CONFIGURED_MESSAGE,
                )
                return

            self._update_job_stage(workspace_id, job_id, "indexing")
            snapshot = self._index_manager.rebuild_workspace(
                workspace_id,
                include_document=(document_id, document_version),
            )
            if snapshot.document_versions.get(
                document_id
            ) != document_version or not self._index_manager.is_document_indexed(
                workspace_id,
                document_id,
                document_version,
            ):
                self._mark_job_failed(
                    workspace_id,
                    job_id,
                    document_id,
                    "INDEX_VALIDATION_FAILED",
                    "Indexed workspace snapshot did not contain the expected document version.",
                )
                return

            if not self._mark_job_ready(workspace_id, job_id, document_id, document_version):
                self._mark_job_failed(
                    workspace_id,
                    job_id,
                    document_id,
                    "INDEX_BUILD_STALE",
                    "Document eligibility changed before indexing could complete.",
                )
        except IntelligenceError as exc:
            self._mark_job_failed(
                workspace_id,
                job_id,
                document_id,
                exc.error_code,
                exc.message,
            )
        except PlatformError as exc:
            self._mark_job_failed(
                workspace_id,
                job_id,
                document_id,
                exc.error_code,
                exc.message,
            )
        except Exception:
            logger.exception("Unexpected error processing job %s", job_id)
            self._mark_job_failed(
                workspace_id,
                job_id,
                document_id,
                "PROCESSING_FAILED",
                "Unexpected error during PDF extraction and chunking.",
            )

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if callable(item):
                    item()
                else:
                    workspace_id, job_id = item
                    try:
                        self._process_extraction_job(workspace_id, job_id)
                    finally:
                        with self._lock:
                            self._tracked_jobs.discard((workspace_id, job_id))
                            should_scan = self._running and not self._shutting_down
                        if should_scan:
                            try:
                                self.scan_pending_jobs()
                            except Exception:
                                logger.exception(
                                    "Pending-job scan failed after job %s completed.", job_id
                                )
            finally:
                self._queue.task_done()

    def shutdown(self, timeout_seconds: float = 10.0) -> None:
        """Stop accepting work, preserve unstarted queued jobs as pending, and join worker."""
        with self._lock:
            if not self._running:
                return
            self._shutting_down = True
            worker = self._worker_thread
            # Drain unstarted items so they remain durably pending in SQLite across restarts.
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, tuple):
                    self._tracked_jobs.discard(item)
                self._queue.task_done()
            self._queue.put(None)

        if worker is not None:
            worker.join(timeout=timeout_seconds)
            if worker.is_alive():
                logger.warning(
                    "Background job worker did not exit within %.1fs; active job may still be running.",
                    timeout_seconds,
                )
        with self._lock:
            self._running = False
            self._shutting_down = False
            self._worker_thread = None
            self._tracked_jobs.clear()
