"""Focused tests for Milestone 2 Stage 5 PDF upload auto-dispatch."""

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.errors import ConflictPlatformError, NotFoundPlatformError
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import get_sqlite_session_factory
from backend.app.main import create_app
from backend.app.models.document import DocumentRecord, ProcessingJobRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from worker.jobs.local_runner import INDEXING_NOT_CONFIGURED_CODE, LocalBackgroundJobRunner

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _make_app(tmp_path: Path):
    db_path = str(tmp_path / "metadata.db")
    storage_dir = str(tmp_path / "storage")
    store = LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="test",
        local_sqlite_path=db_path,
        local_storage_dir=storage_dir,
    )
    app.dependency_overrides[get_session_store] = lambda: store
    return app, db_path, storage_dir


def _auth_and_workspace(client: TestClient, name: str = "Dispatch WS") -> tuple[dict[str, str], str]:
    tok = client.post("/api/v1/auth/local-session").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}
    ws_id = client.post("/api/v1/workspaces", headers=headers, json={"name": name}).json()[
        "workspace_id"
    ]
    return headers, ws_id


def _fake_extract(pdf_path: Path, document_id: str, document_version: int):
    pages = [
        PersistedPageExtraction(
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            raw_text="Auto-dispatched PDF text.",
            normalized_text="Auto-dispatched PDF text.",
            extractor_name="synthetic_test_extractor",
            extractor_version="0.0.1",
            is_empty_text=False,
            suspected_scanned=False,
            char_count=25,
        )
    ]
    chunks = [
        PersistedTextChunk(
            chunk_id=f"{document_id}_v{document_version}_p1_c0",
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            chunk_index=0,
            text="Auto-dispatched PDF text.",
            token_count=4,
            tokenizer_id="synthetic-test-tokenizer",
            chunking_config_id="test_cfg",
            char_start=0,
            char_end=25,
        )
    ]
    return pages, chunks


def _wait_terminal(factory, job_id: str, timeout: float = 5.0) -> ProcessingJobRecord:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with factory() as session:
            job = session.get(ProcessingJobRecord, job_id)
            if job is not None and job.status in {"ready", "failed"}:
                return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_upload_auto_dispatches_and_persists_without_premature_ready(tmp_path: Path) -> None:
    """Upload -> auto-dispatch -> extract -> persist pages/chunks -> INDEXING_NOT_CONFIGURED."""
    app, db_path, storage_dir = _make_app(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    repo = SQLiteExtractionRepository(factory)
    done_event = threading.Event()

    def _tracked_extract(pdf_path: Path, doc_id: str, ver: int):
        try:
            return _fake_extract(pdf_path, doc_id, ver)
        finally:
            done_event.set()

    runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_dir,
        extraction_repo=repo,
        extraction_fn=_tracked_extract,
    )
    runner.start()
    app.state.job_runner = runner
    try:
        client = TestClient(app)
        headers, ws_id = _auth_and_workspace(client)
        res = client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("auto.pdf", SAMPLE_PDF, "application/pdf")},
        )
        assert res.status_code == 201
        body = res.json()
        doc_id = body["document"]["document_id"]
        job_id = body["job"]["job_id"]
        assert body["job"]["status"] == "pending"

        assert done_event.wait(timeout=5.0)
        job = _wait_terminal(factory, job_id)
        assert job.status == "failed"
        assert job.stage == "failed"
        assert job.error_code == INDEXING_NOT_CONFIGURED_CODE

        pages = repo.list_pages(ws_id, doc_id, 1)
        chunks = repo.list_chunks(ws_id, doc_id, 1)
        assert len(pages) == 1
        assert len(chunks) == 1
        assert pages[0].normalized_text == "Auto-dispatched PDF text."

        with factory() as session:
            doc = session.get(DocumentRecord, doc_id)
            assert doc is not None
            assert doc.page_count == 1
            assert doc.processing_state == "failed"
    finally:
        runner.shutdown(timeout_seconds=5.0)


def test_upload_preserves_pending_job_when_runner_unavailable_or_queue_full(
    tmp_path: Path,
) -> None:
    """Runner missing, unavailable, or queue-full keeps the uploaded PDF and pending job."""
    app, db_path, _ = _make_app(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    client = TestClient(app)
    headers, ws_id = _auth_and_workspace(client)

    # Case 1: no runner attached
    app.state.job_runner = None
    r1 = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("no_runner.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert r1.status_code == 201
    j1_id = r1.json()["job"]["job_id"]
    with factory() as session:
        j1 = session.get(ProcessingJobRecord, j1_id)
        assert j1 is not None and j1.status == "pending"

    class _FailingRunner:
        def __init__(self, code: str) -> None:
            self._code = code

        def submit_job(self, workspace_id: str, job_id: str) -> bool:
            raise ConflictPlatformError("Deferred.", error_code=self._code)

    # Case 2: runner shutting down / unavailable
    app.state.job_runner = _FailingRunner("RUNNER_NOT_ACCEPTING")
    r2 = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("stopping.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert r2.status_code == 201
    j2_id = r2.json()["job"]["job_id"]
    with factory() as session:
        j2 = session.get(ProcessingJobRecord, j2_id)
        assert j2 is not None and j2.status == "pending"

    # Case 3: queue full
    app.state.job_runner = _FailingRunner("JOB_QUEUE_FULL")
    r3 = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("full.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert r3.status_code == 201
    j3_id = r3.json()["job"]["job_id"]
    with factory() as session:
        j3 = session.get(ProcessingJobRecord, j3_id)
        assert j3 is not None and j3.status == "pending"


def test_dispatch_occurs_after_commit_and_not_on_db_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spy runner observes committed DB records; failed commit never dispatches."""
    app, db_path, storage_dir = _make_app(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    observed: list[tuple[str, str, bool]] = []

    class _SpyRunner:
        def submit_job(self, workspace_id: str, job_id: str) -> bool:
            with factory() as session:
                job = session.get(ProcessingJobRecord, job_id)
                exists = job is not None and job.workspace_id == workspace_id
            observed.append((workspace_id, job_id, exists))
            return True

    app.state.job_runner = _SpyRunner()
    client = TestClient(app)
    headers, ws_id = _auth_and_workspace(client)
    ws_other = client.post("/api/v1/workspaces", headers=headers, json={"name": "Other"}).json()[
        "workspace_id"
    ]

    ok = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("committed.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert ok.status_code == 201
    job_id = ok.json()["job"]["job_id"]
    assert observed == [(ws_id, job_id, True)]

    # Cross-workspace submission rejected by real runner
    real_runner = LocalBackgroundJobRunner(
        session_factory=factory,
        storage_root=storage_dir,
        extraction_fn=_fake_extract,
    )
    with pytest.raises(NotFoundPlatformError):
        real_runner.submit_job(ws_other, job_id)

    # DB failure during upload must NOT dispatch
    observed.clear()

    def _failing_commit(self):
        raise RuntimeError("Simulated DB commit failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)
    fail_res = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("rollback.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert fail_res.status_code == 500
    assert observed == []
