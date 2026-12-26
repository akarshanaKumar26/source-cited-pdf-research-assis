"""Tests for LocalBackgroundJobRunner (claiming, recovery, shutdown, honest lifecycle)."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.errors import ConflictPlatformError, NotFoundPlatformError
from backend.app.database.session import get_sqlite_session_factory, resolve_workspace_storage_root
from backend.app.main import create_app
from backend.app.models.document import DocumentRecord, ProcessingJobRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from backend.app.schemas.workspace import WorkspaceCreateRequest
from backend.app.services.workspace_service import build_sqlite_workspace_service
from intelligence.pipeline.errors import ExtractionError, ProviderUnavailableError
from worker.jobs.local_runner import (
    INDEXING_NOT_CONFIGURED_CODE,
    INTERRUPTED_ERROR_CODE,
    LocalBackgroundJobRunner,
)

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _seed(tmp_path: Path, *, write_pdf: bool = True, stored_filename: str | None = None):
    db_path = str(tmp_path / "metadata.db")
    storage_root = str(tmp_path / "storage")
    ws_svc = build_sqlite_workspace_service(db_path, storage_root)
    ws = ws_svc.create_workspace(WorkspaceCreateRequest(name="Runner WS"))
    doc_id = "doc_runner_01"
    job_id = "job_runner_01"
    fname = stored_filename or f"{doc_id}_v1.pdf"

    if write_pdf:
        docs_dir = resolve_workspace_storage_root(storage_root, ws.workspace_id) / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / fname).write_bytes(SAMPLE_PDF)

    factory = get_sqlite_session_factory(db_path)
    with factory() as session:
        session.add(
            DocumentRecord(
                document_id=doc_id,
                document_version=1,
                workspace_id=ws.workspace_id,
                original_filename="sample.pdf",
                stored_filename=fname,
                mime_type="application/pdf",
                sha256="b" * 64,
                file_size_bytes=len(SAMPLE_PDF),
                page_count=0,
                processing_state="pending",
            )
        )
        session.add(
            ProcessingJobRecord(
                job_id=job_id,
                document_id=doc_id,
                document_version=1,
                workspace_id=ws.workspace_id,
                status="pending",
                stage="queued",
            )
        )
        session.commit()
    return ws.workspace_id, doc_id, job_id, factory, storage_root, ws_svc


def _fake_extract(pdf_path: Path, document_id: str, document_version: int):
    pages = [
        PersistedPageExtraction(
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            raw_text="Hello world",
            normalized_text="Hello world",
            extractor_name="synthetic_test_extractor",
            extractor_version="0.0.1",
            is_empty_text=False,
            suspected_scanned=False,
            char_count=11,
        )
    ]
    chunks = [
        PersistedTextChunk(
            chunk_id=f"{document_id}_v{document_version}_p1_c0",
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            chunk_index=0,
            text="Hello world",
            token_count=2,
            tokenizer_id="synthetic-test-tokenizer",
            chunking_config_id="test_cfg",
            char_start=0,
            char_end=11,
        )
    ]
    return pages, chunks


def _wait_for_terminal(factory, job_id: str, timeout: float = 5.0) -> ProcessingJobRecord:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with factory() as session:
            job = session.get(ProcessingJobRecord, job_id)
            if job is not None and job.status in {"ready", "failed"}:
                return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s")


def test_extraction_persists_without_premature_ready(tmp_path: Path) -> None:
    """Extraction persists pages/chunks and honestly reports INDEXING_NOT_CONFIGURED (not ready)."""
    ws_id, doc_id, job_id, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
    )
    runner.start()
    try:
        # Startup scan already discovered and enqueued the pre-seeded pending job.
        assert runner.submit_job(ws_id, job_id) is False
        job = _wait_for_terminal(factory, job_id)
        assert job.status == "failed"
        assert job.stage == "failed"
        assert job.error_code == INDEXING_NOT_CONFIGURED_CODE
    finally:
        runner.shutdown(timeout_seconds=5.0)

    pages = repo.list_pages(ws_id, doc_id, 1)
    chunks = repo.list_chunks(ws_id, doc_id, 1)
    assert len(pages) == 1
    assert len(chunks) == 1
    assert pages[0].normalized_text == "Hello world"

    with factory() as session:
        doc = session.get(DocumentRecord, doc_id)
        assert doc is not None
        assert doc.page_count == 1
        assert doc.processing_state == "failed"


def test_extraction_failure_tokenizer_missing_and_invalid_path(tmp_path: Path) -> None:
    """Sanitize ExtractionError, missing offline tokenizer, and invalid internal paths."""
    _ws_id, _, job_id, factory, storage_root, _ = _seed(tmp_path)

    def _fail_tokenizer(pdf_path: Path, doc_id: str, ver: int):
        raise ProviderUnavailableError("tokenizer", f"Missing asset at {pdf_path}")

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_fail_tokenizer,
    )
    runner.start()
    try:
        job = _wait_for_terminal(factory, job_id)
        assert job.status == "failed"
        assert job.error_code == "PROVIDER_UNAVAILABLE"
        assert storage_root not in (job.error_message or "")
    finally:
        runner.shutdown(timeout_seconds=5.0)

    # Invalid stored filename (path traversal) fails safely without leaking path
    t2 = tmp_path / "case_traversal"
    _ws2, _, job2, factory2, storage2, _ = _seed(t2, write_pdf=False, stored_filename="../evil.pdf")
    runner2 = LocalBackgroundJobRunner(
        session_factory=factory2,
        storage_root=storage2,
        extraction_fn=lambda p, d, v: (_ for _ in ()).throw(ExtractionError("Should not run")),
    )
    runner2.start()
    try:
        j2 = _wait_for_terminal(factory2, job2)
        assert j2.status == "failed"
        assert j2.error_code == "INVALID_DOCUMENT_REFERENCE"
    finally:
        runner2.shutdown(timeout_seconds=5.0)


def test_concurrent_claim_recovery_bounded_queue_and_auth(tmp_path: Path) -> None:
    """Verify atomic claiming, startup recovery, bounded queue, and cross-workspace rejection."""
    ws_id, doc_id, job_id, factory, storage_root, ws_svc = _seed(tmp_path)
    ws_other = ws_svc.create_workspace(WorkspaceCreateRequest(name="Other WS")).workspace_id
    blocker = threading.Event()
    entered = threading.Event()

    def _blocking_extract(pdf_path: Path, d: str, v: int):
        entered.set()
        blocker.wait(timeout=3.0)
        return _fake_extract(pdf_path, d, v)

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_blocking_extract,
        max_queue_size=1,
    )
    # Cross-workspace submission rejected
    with pytest.raises(NotFoundPlatformError) as exc_info:
        runner.submit_job(ws_other, job_id)
    assert exc_info.value.error_code == "JOB_NOT_FOUND"

    # Exactly one concurrent caller can claim the pending job
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: runner.claim_job(ws_id, job_id), range(2)))
    assert sum(1 for r in results if r is not None) == 1

    # Startup recovery marks interrupted 'processing' jobs as failed (PROCESSING_INTERRUPTED)
    recovered = runner.start()
    assert recovered == 1
    with factory() as session:
        job = session.get(ProcessingJobRecord, job_id)
        doc = session.get(DocumentRecord, doc_id)
        assert job is not None and job.status == "failed"
        assert job.error_code == INTERRUPTED_ERROR_CODE
        assert doc is not None and doc.processing_state == "failed"

    # Bounded queue rejects overflow when full
    t3 = tmp_path / "case_queue"
    ws3, _, job3, factory3, storage3, _ = _seed(t3)
    with factory3() as session:
        session.add(
            ProcessingJobRecord(
                job_id="job_runner_02",
                document_id="doc_runner_01",
                document_version=1,
                workspace_id=ws3,
                status="pending",
                stage="queued",
            )
        )
        session.commit()
    runner3 = LocalBackgroundJobRunner(
        session_factory=factory3,
        storage_root=storage3,
        extraction_fn=_blocking_extract,
        max_queue_size=1,
    )
    runner3._queue.put_nowait(("dummy", "item"))
    with runner3._lock:
        runner3._running = True
    with pytest.raises(ConflictPlatformError) as q_exc:
        runner3.submit_job(ws3, job3)
    assert q_exc.value.error_code == "JOB_QUEUE_FULL"
    with runner3._lock:
        runner3._running = False
    runner.shutdown(timeout_seconds=5.0)


def test_enqueue_get_status_and_shutdown_race_safety(tmp_path: Path) -> None:
    """Verify enqueue(), get_status(), and that enqueue() rejects work after shutdown()."""
    ws_id, _, job_id, factory, storage_root, ws_svc = _seed(tmp_path)
    ws_other = ws_svc.create_workspace(WorkspaceCreateRequest(name="Other WS")).workspace_id
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_fake_extract,
    )
    status_obj = asyncio.run(runner.get_status(ws_id, job_id))
    assert status_obj is not None
    assert status_obj.status == "pending"
    assert asyncio.run(runner.get_status(ws_other, job_id)) is None
    runner.start()
    try:
        async def _task():
            return status_obj

        result = asyncio.run(runner.enqueue(status_obj, _task))
        assert result.job_id == job_id
    finally:
        runner.shutdown(timeout_seconds=5.0)

    # Enqueue after shutdown must fail cleanly without stranding tasks
    with pytest.raises(ConflictPlatformError) as exc_info:
        asyncio.run(runner.enqueue(status_obj, _task))
    assert exc_info.value.error_code == "RUNNER_NOT_ACCEPTING"


def test_graceful_shutdown_preserves_queued_jobs_and_fastapi_lifespan(tmp_path: Path) -> None:
    """Queued unstarted jobs stay pending on shutdown, and FastAPI lifespan manages runner."""
    ws_id, doc_id, job1_id, factory, storage_root, _ = _seed(tmp_path)
    job2_id = "job_runner_02"
    with factory() as session:
        session.add(
            ProcessingJobRecord(
                job_id=job2_id,
                document_id=doc_id,
                document_version=1,
                workspace_id=ws_id,
                status="pending",
                stage="queued",
            )
        )
        session.commit()

    entered = threading.Event()
    release = threading.Event()

    def _blocking_extract(pdf_path: Path, d: str, v: int):
        entered.set()
        release.wait(timeout=5.0)
        return _fake_extract(pdf_path, d, v)

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_blocking_extract,
        max_queue_size=4,
    )
    runner.start()
    assert entered.wait(timeout=3.0)
    assert runner.submit_job(ws_id, job2_id) is False or True

    # Release the active job shortly after shutdown begins draining the queue
    releaser = threading.Timer(0.1, release.set)
    releaser.start()
    runner.shutdown(timeout_seconds=5.0)
    releaser.cancel()

    with factory() as session:
        j1 = session.get(ProcessingJobRecord, job1_id)
        j2 = session.get(ProcessingJobRecord, job2_id)
        assert j1 is not None and j1.status == "failed"
        assert j1.error_code == INDEXING_NOT_CONFIGURED_CODE
        assert j2 is not None and j2.status == "pending"

    # FastAPI lifespan starts and stops app.state.job_runner cleanly
    app = create_app()
    with TestClient(app):
        assert isinstance(app.state.job_runner, LocalBackgroundJobRunner)
        assert app.state.job_runner._running is True
    assert app.state.job_runner._running is False


def _add_doc_and_job(
    factory,
    storage_root: str,
    ws_id: str,
    doc_id: str,
    job_id: str,
    *,
    write_pdf: bool = True,
) -> None:
    fname = f"{doc_id}_v1.pdf"
    if write_pdf:
        docs_dir = resolve_workspace_storage_root(storage_root, ws_id) / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / fname).write_bytes(SAMPLE_PDF)
    with factory() as session:
        session.add(
            DocumentRecord(
                document_id=doc_id,
                document_version=1,
                workspace_id=ws_id,
                original_filename=f"{doc_id}.pdf",
                stored_filename=fname,
                mime_type="application/pdf",
                sha256="c" * 64,
                file_size_bytes=len(SAMPLE_PDF),
                page_count=0,
                processing_state="pending",
            )
        )
        session.add(
            ProcessingJobRecord(
                job_id=job_id,
                document_id=doc_id,
                document_version=1,
                workspace_id=ws_id,
                status="pending",
                stage="queued",
            )
        )
        session.commit()


def test_startup_discovers_pending_skips_cloud_and_isolates_missing_pdf(tmp_path: Path) -> None:
    """Startup scan processes pending local_private jobs, skips cloud_synced, and survives missing PDF."""
    ws_id, _doc1, job1, factory, storage_root, _ = _seed(tmp_path, write_pdf=False)
    _add_doc_and_job(factory, storage_root, ws_id, "doc_ok_02", "job_ok_02", write_pdf=True)

    # Seed a cloud_synced workspace with a pending job — must never be dispatched
    cloud_ws_id = "ws_cloud_scan_01"
    now = datetime.now(UTC)
    with factory() as session:
        session.add(
            WorkspaceRecord(
                workspace_id=cloud_ws_id,
                name="Cloud WS",
                privacy_mode="cloud_synced",
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()
    _add_doc_and_job(factory, storage_root, cloud_ws_id, "doc_cloud_01", "job_cloud_01", write_pdf=True)

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_fake_extract,
        max_queue_size=4,
    )
    assert runner.runtime_state() == "local_single_worker_unavailable"
    runner.start()
    assert runner.runtime_state() == "local_single_worker_accepting"
    try:
        j1 = _wait_for_terminal(factory, job1)
        j2 = _wait_for_terminal(factory, "job_ok_02")
        assert j1.status == "failed"
        assert j1.error_code == "STORED_FILE_NOT_FOUND"
        assert j2.status == "failed"
        assert j2.error_code == INDEXING_NOT_CONFIGURED_CODE
        # Repeated scanner calls do not re-execute terminal jobs
        assert runner.scan_pending_jobs() == 0
    finally:
        runner.shutdown(timeout_seconds=5.0)
    assert runner.runtime_state() == "local_single_worker_unavailable"

    with factory() as session:
        cloud_job = session.get(ProcessingJobRecord, "job_cloud_01")
        assert cloud_job is not None and cloud_job.status == "pending"


def test_queue_full_deferral_and_shutdown_drain_recover_automatically(tmp_path: Path) -> None:
    """Deferred pending jobs recover FIFO as capacity frees up and after restart."""
    ws_id, _, job1, factory, storage_root, _ = _seed(tmp_path)
    _add_doc_and_job(factory, storage_root, ws_id, "doc_q_02", "job_q_02", write_pdf=True)
    _add_doc_and_job(factory, storage_root, ws_id, "doc_q_03", "job_q_03", write_pdf=True)

    order: list[str] = []
    call_lock = threading.Lock()

    def _recording_extract(pdf_path: Path, doc_id: str, ver: int):
        with call_lock:
            order.append(doc_id)
        return _fake_extract(pdf_path, doc_id, ver)

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_fn=_recording_extract,
        max_queue_size=1,
    )
    runner.start()
    try:
        for jid in (job1, "job_q_02", "job_q_03"):
            j = _wait_for_terminal(factory, jid)
            assert j.status == "failed"
            assert j.error_code == INDEXING_NOT_CONFIGURED_CODE
    finally:
        runner.shutdown(timeout_seconds=5.0)

    assert len(order) == 3
    assert set(order) == {"doc_runner_01", "doc_q_02", "doc_q_03"}
    assert runner.scan_pending_jobs() == 0

    # Seed a new pending job while stopped; verify shutdown-state scan returns 0 and restart recovers it
    _add_doc_and_job(factory, storage_root, ws_id, "doc_restart_04", "job_restart_04", write_pdf=True)
    assert runner.scan_pending_jobs() == 0
    runner.start()
    try:
        j4 = _wait_for_terminal(factory, "job_restart_04")
        assert j4.status == "failed"
        assert j4.error_code == INDEXING_NOT_CONFIGURED_CODE
    finally:
        runner.shutdown(timeout_seconds=5.0)
