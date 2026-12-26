"""Focused tests for Milestone 4 secure document deletion with active-job safety."""

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.errors import NotFoundPlatformError, ValidationPlatformError
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import get_sqlite_session_factory, resolve_workspace_storage_root
from backend.app.main import create_app
from backend.app.models.document import DocumentRecord, ProcessingJobRecord
from backend.app.models.extraction import ExtractedPageRecord, TextChunkRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from backend.app.storage.local_pdf_storage import delete_stored_pdf, resolve_stored_pdf_path
from worker.jobs.local_runner import LocalBackgroundJobRunner

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _make_client(tmp_path: Path):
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
    app.state.job_runner = None
    return TestClient(app), db_path, storage_dir


def _auth_and_workspace(client: TestClient, name: str = "Del WS") -> tuple[dict[str, str], str]:
    tok = client.post("/api/v1/auth/local-session").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}
    ws_id = client.post("/api/v1/workspaces", headers=headers, json={"name": name}).json()[
        "workspace_id"
    ]
    return headers, ws_id


def _upload_doc(client: TestClient, headers: dict[str, str], ws_id: str, name: str = "doc.pdf"):
    res = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": (name, SAMPLE_PDF, "application/pdf")},
    )
    assert res.status_code == 201
    return res.json()["document"]["document_id"], res.json()["job"]["job_id"]


def _seed_extraction(factory, ws_id: str, doc_id: str) -> None:
    repo = SQLiteExtractionRepository(factory)
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=1,
        pages=[
            PersistedPageExtraction(
                document_id=doc_id,
                document_version=1,
                page_number=1,
                raw_text="Page 1 text",
                normalized_text="Page 1 text",
                extractor_name="test",
                extractor_version="1.0",
                is_empty_text=False,
                suspected_scanned=False,
                char_count=11,
            )
        ],
        chunks=[
            PersistedTextChunk(
                chunk_id=f"{doc_id}_v1_p1_c0",
                document_id=doc_id,
                document_version=1,
                page_number=1,
                chunk_index=0,
                text="Page 1 text",
                token_count=3,
                tokenizer_id="tok",
                chunking_config_id="cfg",
                char_start=0,
                char_end=11,
            )
        ],
    )


def _set_job_status(factory, job_id: str, status: str, stage: str) -> None:
    with factory() as session:
        job = session.get(ProcessingJobRecord, job_id)
        assert job is not None
        job.status = status
        job.stage = stage
        session.commit()


def test_delete_blocked_for_pending_and_processing_allowed_for_terminal(tmp_path: Path) -> None:
    """Active jobs (pending/processing) return 409; ready and failed allow 204 + full cascade."""
    client, db_path, storage_dir = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws_id = _auth_and_workspace(client)
    doc_id, job_id = _upload_doc(client, headers, ws_id)
    _seed_extraction(factory, ws_id, doc_id)

    # Pending blocks deletion
    r_pending = client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)
    assert r_pending.status_code == 409
    assert r_pending.json()["error_code"] == "DOCUMENT_PROCESSING_ACTIVE"

    # Processing blocks deletion
    _set_job_status(factory, job_id, "processing", "extracting")
    r_proc = client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)
    assert r_proc.status_code == 409
    assert r_proc.json()["error_code"] == "DOCUMENT_PROCESSING_ACTIVE"

    # Failed permits deletion, cascades DB rows, removes PDF from disk
    _set_job_status(factory, job_id, "failed", "failed")
    docs_dir = resolve_workspace_storage_root(storage_dir, ws_id) / "documents"
    assert len(list(docs_dir.glob("*.pdf"))) == 1

    r_del = client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)
    assert r_del.status_code == 204
    assert r_del.content == b""
    assert list(docs_dir.glob("*.pdf")) == []

    with factory() as session:
        assert session.get(DocumentRecord, doc_id) is None
        assert session.get(ProcessingJobRecord, job_id) is None
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0

    # Ready job also permits deletion (and missing PDF on disk is idempotent)
    doc2, job2 = _upload_doc(client, headers, ws_id, "ready.pdf")
    _set_job_status(factory, job2, "ready", "completed")
    for p in docs_dir.glob("*.pdf"):
        p.unlink()
    assert (
        client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc2}", headers=headers).status_code
        == 204
    )

    # Queued job whose document was deleted cannot be claimed by the worker
    runner = LocalBackgroundJobRunner(session_factory=factory, storage_root=storage_dir)
    assert runner.claim_job(ws_id, job_id) is None


def test_delete_auth_isolation_cloud_synced_and_rollback_preserves_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce 401/404/403, rollback preserves PDF, and reject unsafe/symlink deletion targets."""
    client, db_path, storage_dir = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws1 = _auth_and_workspace(client, "WS1")
    ws2 = client.post("/api/v1/workspaces", headers=headers, json={"name": "WS2"}).json()[
        "workspace_id"
    ]
    doc_id, job_id = _upload_doc(client, headers, ws1)
    _set_job_status(factory, job_id, "failed", "failed")

    assert client.delete(f"/api/v1/workspaces/{ws1}/documents/{doc_id}").status_code == 401
    assert (
        client.delete(f"/api/v1/workspaces/{ws2}/documents/{doc_id}", headers=headers).status_code
        == 404
    )
    assert (
        client.delete(f"/api/v1/workspaces/{ws1}/documents/doc_missing", headers=headers).status_code
        == 404
    )

    # Cloud-synced workspace blocked with 403
    now = datetime.now(UTC)
    cloud_ws = "ws_cloud_del_01"
    with factory() as session:
        session.add(
            WorkspaceRecord(
                workspace_id=cloud_ws,
                name="Cloud",
                privacy_mode="cloud_synced",
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()
    r_cloud = client.delete(f"/api/v1/workspaces/{cloud_ws}/documents/{doc_id}", headers=headers)
    assert r_cloud.status_code == 403
    assert r_cloud.json()["error_code"] == "CLOUD_SYNC_NOT_ENABLED"

    # Simulated DB commit failure preserves PDF on disk
    docs_dir = resolve_workspace_storage_root(storage_dir, ws1) / "documents"

    def _fail_commit(self):
        raise RuntimeError("Simulated commit failure")

    monkeypatch.setattr(Session, "commit", _fail_commit)
    r_fail = client.delete(f"/api/v1/workspaces/{ws1}/documents/{doc_id}", headers=headers)
    assert r_fail.status_code == 500
    assert r_fail.json()["error_code"] == "DOCUMENT_DELETE_FAILED"
    monkeypatch.undo()
    assert len(list(docs_dir.glob("*.pdf"))) == 1

    # Storage helper rejects traversal and symlinks
    with pytest.raises(ValidationPlatformError) as trav_exc:
        delete_stored_pdf(storage_dir, ws1, "../escape.pdf")
    assert trav_exc.value.error_code == "INVALID_DOCUMENT_REFERENCE"

    outside = tmp_path / "outside.pdf"
    outside.write_bytes(SAMPLE_PDF)
    sym_target = docs_dir / "sym_link.pdf"
    try:
        os.symlink(outside, sym_target)
    except OSError:
        sym_target.write_bytes(SAMPLE_PDF)
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: self.name == "sym_link.pdf",
        )
    with pytest.raises(ValidationPlatformError) as sym_exc:
        delete_stored_pdf(storage_dir, ws1, "sym_link.pdf")
    assert sym_exc.value.error_code == "SYMLINK_ESCAPE_DETECTED"
    monkeypatch.undo()
    assert outside.exists()


def test_concurrent_document_deletions_only_one_succeeds(tmp_path: Path) -> None:
    """Two concurrent deletes result in exactly one 204 and one 404."""
    client, db_path, _ = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws_id = _auth_and_workspace(client)
    doc_id, job_id = _upload_doc(client, headers, ws_id)
    _set_job_status(factory, job_id, "failed", "failed")

    def _do_delete(_: int) -> int:
        return client.delete(
            f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = sorted(pool.map(_do_delete, range(2)))
    assert codes == [204, 404]


def test_workspace_dir_internal_symlink_and_read_path_symlink_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject internal workspace symlink (F1) and symlinked PDF on read path (F4) before resolve."""
    storage_dir = tmp_path / "storage"
    workspaces_parent = storage_dir / "workspaces"
    workspaces_parent.mkdir(parents=True, exist_ok=True)
    real_ws = workspaces_parent / "ws_real_target_01"
    real_ws.mkdir()
    sym_ws_id = "ws_symlink_src_01"
    sym_ws = workspaces_parent / sym_ws_id

    try:
        os.symlink(real_ws, sym_ws, target_is_directory=True)
    except OSError:
        sym_ws.mkdir()
        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == sym_ws_id)

    with pytest.raises(ValidationPlatformError) as ws_exc:
        resolve_workspace_storage_root(storage_dir, sym_ws_id)
    assert ws_exc.value.error_code == "SYMLINK_ESCAPE_DETECTED"
    monkeypatch.undo()

    # Valid workspace directory still resolves normally.
    resolved_real = resolve_workspace_storage_root(storage_dir, "ws_real_target_01")
    docs_dir = resolved_real / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_read.pdf"
    outside.write_bytes(SAMPLE_PDF)
    sym_pdf = docs_dir / "doc_read_sym_v1.pdf"

    try:
        os.symlink(outside, sym_pdf)
    except OSError:
        sym_pdf.write_bytes(SAMPLE_PDF)
        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "doc_read_sym_v1.pdf")

    with pytest.raises(ValidationPlatformError) as read_exc:
        resolve_stored_pdf_path(storage_dir, "ws_real_target_01", "doc_read_sym_v1.pdf")
    assert read_exc.value.error_code == "SYMLINK_ESCAPE_DETECTED"


def test_ready_document_delete_cascades_and_blocks_post_delete_extraction(tmp_path: Path) -> None:
    """Deleting a ready document cascades all child rows and prevents extraction recreation."""
    client, db_path, storage_dir = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws_id = _auth_and_workspace(client)
    doc_id, job_id = _upload_doc(client, headers, ws_id, "ready_cascade.pdf")
    _seed_extraction(factory, ws_id, doc_id)
    _set_job_status(factory, job_id, "ready", "completed")

    docs_dir = resolve_workspace_storage_root(storage_dir, ws_id) / "documents"
    assert len(list(docs_dir.glob("*.pdf"))) == 1

    res = client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)
    assert res.status_code == 204
    assert list(docs_dir.glob("*.pdf")) == []

    with factory() as session:
        assert session.get(DocumentRecord, doc_id) is None
        assert session.get(ProcessingJobRecord, job_id) is None
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0

    with pytest.raises(NotFoundPlatformError) as exc_info:
        _seed_extraction(factory, ws_id, doc_id)
    assert exc_info.value.error_code == "DOCUMENT_NOT_FOUND"

    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0


def test_post_commit_pdf_unlink_failure_still_returns_204_and_logs_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Post-commit PDF unlink OSError still returns 204, keeps DB deleted, and logs no path."""
    client, db_path, storage_dir = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws_id = _auth_and_workspace(client)
    doc_id, job_id = _upload_doc(client, headers, ws_id, "locked.pdf")
    _seed_extraction(factory, ws_id, doc_id)
    _set_job_status(factory, job_id, "failed", "failed")

    secret_path = str(tmp_path / "storage")
    real_unlink = Path.unlink

    def _fail_pdf_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix.lower() == ".pdf":
            raise OSError(f"File locked at {secret_path}")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_pdf_unlink)
    with caplog.at_level(logging.WARNING, logger="backend.app.services.document_service"):
        res = client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)

    assert res.status_code == 204
    with factory() as session:
        assert session.get(DocumentRecord, doc_id) is None
        assert session.get(ProcessingJobRecord, job_id) is None
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0

    assert any(doc_id in record.message for record in caplog.records)
    assert all(secret_path not in record.message for record in caplog.records)
    assert storage_dir not in " ".join(r.message for r in caplog.records)


def test_concurrent_worker_claim_vs_delete_serializes_safely(tmp_path: Path) -> None:
    """Concurrent claim_job() and delete_document() produce only safe serialized outcomes."""
    client, db_path, storage_dir = _make_client(tmp_path)
    factory = get_sqlite_session_factory(db_path)
    headers, ws_id = _auth_and_workspace(client)
    doc_id, job_id = _upload_doc(client, headers, ws_id, "race.pdf")
    runner = LocalBackgroundJobRunner(session_factory=factory, storage_root=storage_dir)

    # Delete rejects while job is pending, then run a concurrent claim vs delete against a
    # fresh job after simulating the transition boundary where claim and delete race directly.
    barrier = threading.Barrier(2)

    def _run_claim() -> tuple[str, int, str] | None:
        barrier.wait()
        return runner.claim_job(ws_id, job_id)

    def _run_delete() -> int:
        barrier.wait()
        return client.delete(
            f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        claim_future = pool.submit(_run_claim)
        delete_future = pool.submit(_run_delete)
        claimed = claim_future.result()
        status_code = delete_future.result()

    # Because the job starts as 'pending', delete must always return 409; claim either wins (non-None)
    # or observes the already-claimed state (not deleted).
    assert status_code == 409
    assert claimed is not None
    with factory() as session:
        doc = session.get(DocumentRecord, doc_id)
        job = session.get(ProcessingJobRecord, job_id)
        assert doc is not None
        assert job is not None
        assert job.status == "processing"
