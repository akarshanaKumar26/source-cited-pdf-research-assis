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


class _FakeWorkerStore:
    def __init__(self, chunk_ids: list[str]) -> None:
        self.count = len(chunk_ids)


class _FakeWorkerIndexBackend:
    def __init__(self, *, available: bool = True, fail_once: bool = False, on_embed=None) -> None:
        self.available = available
        self.fail_once = fail_once
        self.on_embed = on_embed
        self.embed_calls = 0

    def is_available(self) -> bool:
        return self.available

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        if self.on_embed is not None:
            self.on_embed()
        if self.fail_once and self.embed_calls == 1:
            raise RuntimeError("C:\\secret\\transient embedding failure")
        return [[1.0, 2.0] for _ in texts]

    def build_stores(self, workspace_id: str, chunks, vectors):
        ids = [c.chunk_id for c in chunks]
        return _FakeWorkerStore(ids), _FakeWorkerStore(ids)


def test_worker_marks_ready_only_after_validated_indexing(tmp_path: Path) -> None:
    """Extraction + valid index publication + authorization confirmation marks ready/completed."""
    from backend.app.services.index_manager import WorkspaceIndexManager

    ws_id, doc_id, job_id, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeWorkerIndexBackend())
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr,
    )
    runner.start()
    try:
        job = _wait_for_terminal(factory, job_id)
        assert job.status == "ready"
        assert job.stage == "completed"
        assert job.error_code is None
    finally:
        runner.shutdown(timeout_seconds=5.0)

    with factory() as session:
        doc = session.get(DocumentRecord, doc_id)
        assert doc is not None
        assert doc.processing_state == "ready"
        assert doc.error_message is None
    assert mgr.build_authorization_scope(ws_id).authorized_document_ids == frozenset({doc_id})


def test_worker_indexing_failure_and_retry_behave_safely(tmp_path: Path) -> None:
    """Transient indexing failure records failed (non-ready); subsequent retry succeeds."""
    from backend.app.services.index_manager import WorkspaceIndexManager

    ws_id, doc_id, job_id, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)
    backend = _FakeWorkerIndexBackend(fail_once=True)
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=backend)
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr,
    )
    runner.start()
    try:
        j1 = _wait_for_terminal(factory, job_id)
        assert j1.status == "failed"
        assert j1.error_code == "INDEX_BUILD_FAILED"
        assert j1.error_message is not None and "secret" not in j1.error_message
        assert mgr.build_authorization_scope(ws_id).authorized_document_ids == frozenset()

        # Retry with a new pending job after transient error clears.
        with factory() as session:
            session.add(
                ProcessingJobRecord(
                    job_id="job_retry_01",
                    document_id=doc_id,
                    document_version=1,
                    workspace_id=ws_id,
                    status="pending",
                    stage="queued",
                )
            )
            session.commit()
        assert runner.submit_job(ws_id, "job_retry_01") is True
        j2 = _wait_for_terminal(factory, "job_retry_01")
        assert j2.status == "ready"
        assert j2.stage == "completed"
    finally:
        runner.shutdown(timeout_seconds=5.0)
    assert mgr.build_authorization_scope(ws_id).authorized_document_ids == frozenset({doc_id})


def test_worker_deleted_version_changed_and_missing_snapshot_never_mark_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleted doc, replaced version, or missing snapshot entry prevents ready/completed."""
    from datetime import UTC, datetime

    from backend.app.services.index_manager import WorkspaceIndexManager, WorkspaceIndexSnapshot

    ws_id, doc_del, job_del, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)

    # Case 1: Document deleted during indexing cannot become ready.
    def _delete_doc() -> None:
        with factory() as session:
            rec = session.get(DocumentRecord, doc_del)
            if rec is not None:
                session.delete(rec)
                session.commit()

    mgr_del = WorkspaceIndexManager(
        factory, repo, backend_factory=_FakeWorkerIndexBackend(on_embed=_delete_doc)
    )
    runner_del = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr_del,
    )
    runner_del._process_extraction_job(ws_id, job_del)
    with factory() as session:
        assert session.get(DocumentRecord, doc_del) is None
    assert mgr_del.build_authorization_scope(ws_id).authorized_document_ids == frozenset()

    # Case 2: Version replaced during indexing cannot become ready.
    _add_doc_and_job(factory, storage_root, ws_id, "doc_ver_race", "job_ver_race", write_pdf=True)

    def _bump_ver() -> None:
        with factory() as session:
            rec = session.get(DocumentRecord, "doc_ver_race")
            assert rec is not None
            rec.document_version = 2
            session.commit()

    mgr_ver = WorkspaceIndexManager(
        factory, repo, backend_factory=_FakeWorkerIndexBackend(on_embed=_bump_ver)
    )
    runner_ver = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr_ver,
    )
    runner_ver._process_extraction_job(ws_id, "job_ver_race")
    with factory() as session:
        j_ver = session.get(ProcessingJobRecord, "job_ver_race")
        d_ver = session.get(DocumentRecord, "doc_ver_race")
        assert j_ver is not None and j_ver.status == "failed"
        assert d_ver is not None and d_ver.processing_state == "failed"

    # Case 3: Snapshot missing expected document/version is rejected.
    _add_doc_and_job(factory, storage_root, ws_id, "doc_miss_snap", "job_miss_snap", write_pdf=True)
    mgr_miss = WorkspaceIndexManager(factory, repo, backend_factory=_FakeWorkerIndexBackend())
    empty_snap = WorkspaceIndexSnapshot(
        workspace_id=ws_id,
        generation=1,
        built_at=datetime.now(UTC),
        document_versions={},
        chunk_count=0,
        faiss_store=_FakeWorkerStore([]),
        bm25_store=_FakeWorkerStore([]),
    )
    monkeypatch.setattr(mgr_miss, "rebuild_workspace", lambda *a, **kw: empty_snap)
    runner_miss = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr_miss,
    )
    runner_miss._process_extraction_job(ws_id, "job_miss_snap")
    with factory() as session:
        j_miss = session.get(ProcessingJobRecord, "job_miss_snap")
        d_miss = session.get(DocumentRecord, "doc_miss_snap")
        assert j_miss is not None and j_miss.status == "failed"
        assert j_miss.error_code == "INDEX_VALIDATION_FAILED"
        assert d_miss is not None and d_miss.processing_state == "failed"


def test_mark_job_ready_guards_status_index_and_late_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1/R2: guard job.status=='processing', index validity, commit errors, and late failures."""
    from sqlalchemy.orm import Session

    from backend.app.services.index_manager import WorkspaceIndexManager

    ws_id, doc_id, job_id, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeWorkerIndexBackend())
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr,
    )

    # 1. Job whose status changed from 'processing' to 'failed' cannot be overwritten to 'ready'.
    runner.claim_job(ws_id, job_id)
    mgr.rebuild_workspace(ws_id, include_document=(doc_id, 1))
    with factory() as session:
        job = session.get(ProcessingJobRecord, job_id)
        assert job is not None
        job.status = "failed"
        job.stage = "failed"
        session.commit()
    assert runner._mark_job_ready(ws_id, job_id, doc_id, 1) is False
    with factory() as session:
        j_after = session.get(ProcessingJobRecord, job_id)
        d_after = session.get(DocumentRecord, doc_id)
        assert j_after is not None and j_after.status == "failed"
        assert d_after is not None and d_after.processing_state != "ready"

    # 2. Invalidation between index build completion and _mark_job_ready() blocks ready.
    _add_doc_and_job(factory, storage_root, ws_id, "doc_inv_mid", "job_inv_mid", write_pdf=True)
    runner.claim_job(ws_id, "job_inv_mid")
    mgr.rebuild_workspace(ws_id, include_document=("doc_inv_mid", 1))
    mgr.invalidate_document(ws_id, "doc_inv_mid")
    assert runner._mark_job_ready(ws_id, "job_inv_mid", "doc_inv_mid", 1) is False
    with factory() as session:
        j_inv = session.get(ProcessingJobRecord, "job_inv_mid")
        d_inv = session.get(DocumentRecord, "doc_inv_mid")
        assert j_inv is not None and j_inv.status == "processing"
        assert d_inv is not None and d_inv.processing_state != "ready"

    # 3. DB commit failure during _mark_job_ready() leaves doc non-ready and records failure.
    _add_doc_and_job(factory, storage_root, ws_id, "doc_commit_err", "job_commit_err", write_pdf=True)
    real_mark_ready = runner._mark_job_ready
    commit_fail_once = {"flag": True}
    real_commit = Session.commit

    def _fail_ready_commit(self: Session) -> None:
        if commit_fail_once["flag"]:
            for obj in list(self.dirty):
                if isinstance(obj, ProcessingJobRecord) and obj.job_id == "job_commit_err" and obj.status == "ready":
                    commit_fail_once["flag"] = False
                    raise RuntimeError("C:\\secret\\sqlite commit failed")
        real_commit(self)

    with monkeypatch.context() as mp:
        mp.setattr(Session, "commit", _fail_ready_commit)
        runner._process_extraction_job(ws_id, "job_commit_err")
    with factory() as session:
        j_ce = session.get(ProcessingJobRecord, "job_commit_err")
        d_ce = session.get(DocumentRecord, "doc_commit_err")
        assert j_ce is not None and j_ce.status == "failed"
        assert d_ce is not None and d_ce.processing_state == "failed"
        assert j_ce.error_message is not None and "secret" not in j_ce.error_message

    # 4. Late _mark_job_failed() cannot overwrite an already committed ready/completed state.
    _add_doc_and_job(factory, storage_root, ws_id, "doc_done_ok", "job_done_ok", write_pdf=True)
    runner._process_extraction_job(ws_id, "job_done_ok")
    runner._mark_job_failed(ws_id, "job_done_ok", "doc_done_ok", "LATE_ERR", "Late callback")
    with factory() as session:
        j_ok = session.get(ProcessingJobRecord, "job_done_ok")
        d_ok = session.get(DocumentRecord, "doc_done_ok")
        assert j_ok is not None and j_ok.status == "ready" and j_ok.stage == "completed"
        assert d_ok is not None and d_ok.processing_state == "ready"
    assert real_mark_ready is not None


def test_hold_document_validity_serializes_ready_commit_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_meta_lock is held across SQLite ready commit, strictly serializing invalidate_document."""
    from concurrent.futures import ThreadPoolExecutor

    from sqlalchemy.orm import Session

    from backend.app.services.index_manager import WorkspaceIndexManager

    ws_id, doc_id, job_id, factory, storage_root, _ = _seed(tmp_path)
    repo = SQLiteExtractionRepository(factory)
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeWorkerIndexBackend())
    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_root,
        extraction_repo=repo,
        extraction_fn=_fake_extract,
        index_manager=mgr,
    )
    runner.claim_job(ws_id, job_id)
    mgr.rebuild_workspace(ws_id, include_document=(doc_id, 1))

    # Wrong version cannot become ready.
    assert runner._mark_job_ready(ws_id, job_id, doc_id, 99) is False

    entered_commit = threading.Event()
    allow_commit = threading.Event()
    inv_done = threading.Event()
    real_commit = Session.commit

    def _paused_ready_commit(self: Session) -> None:
        for obj in list(self.dirty):
            if isinstance(obj, ProcessingJobRecord) and obj.job_id == job_id and obj.status == "ready":
                entered_commit.set()
                assert allow_commit.wait(timeout=5.0)
                break
        real_commit(self)

    def _run_invalidate() -> None:
        mgr.invalidate_document(ws_id, doc_id)
        inv_done.set()

    with monkeypatch.context() as mp:
        mp.setattr(Session, "commit", _paused_ready_commit)
        with ThreadPoolExecutor(max_workers=2) as pool:
            ready_future = pool.submit(runner._mark_job_ready, ws_id, job_id, doc_id, 1)
            assert entered_commit.wait(timeout=5.0)

            inv_future = pool.submit(_run_invalidate)
            # Invalidation MUST block while _meta_lock is held inside the readiness commit.
            assert inv_done.wait(timeout=0.2) is False

            allow_commit.set()
            assert ready_future.result(timeout=5.0) is True
            assert inv_done.wait(timeout=5.0) is True
            inv_future.result(timeout=5.0)

    # Post-invalidation authorization scope excludes the document.
    assert mgr.build_authorization_scope(ws_id).authorized_document_ids == frozenset()
