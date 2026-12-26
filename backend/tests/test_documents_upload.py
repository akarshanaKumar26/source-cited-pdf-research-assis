"""Focused tests for Stage 0 fixes and Phase 2-B PDF upload, storage, and job lifecycle."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.errors import PlatformError
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import (
    _ACTIVE_ENGINES,
    dispose_sqlite_engine,
    get_sqlite_session_factory,
    resolve_workspace_storage_root,
)
from backend.app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _schema_validator(name: str) -> Draft202012Validator:
    resources = []
    target = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == name:
            target = data
    assert target is not None
    return Draft202012Validator(target, registry=Registry().with_resources(resources))


DOC_VALIDATOR = _schema_validator("document_metadata.v1.schema.json")
JOB_VALIDATOR = _schema_validator("processing_job.v1.schema.json")
ERR_VALIDATOR = _schema_validator("error_response.v1.schema.json")


def _make_client(
    tmp_path: Path,
    *,
    max_upload_size_bytes: int = 1024 * 1024,
    app_env: str = "test",
) -> TestClient:
    db_path = tmp_path / "metadata.db"
    storage_dir = tmp_path / "storage"
    store = LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env=app_env,
        local_sqlite_path=str(db_path),
        local_storage_dir=str(storage_dir),
        max_upload_size_bytes=max_upload_size_bytes,
    )
    app.dependency_overrides[get_session_store] = lambda: store
    return TestClient(app)


def _auth_and_workspace(client: TestClient) -> tuple[dict[str, str], str]:
    token = client.post("/api/v1/auth/local-session").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    ws_id = client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "Upload Workspace"},
    ).json()["workspace_id"]
    return headers, ws_id


def test_atomic_session_renewal_prevents_concurrent_double_success() -> None:
    """Concurrent renewals of the same token must succeed at most once."""
    store = LocalSessionStore()
    token, _ = store.issue_session(ttl_seconds=60)

    def _try_renew() -> str:
        try:
            new_tok, _ = store.renew_session(token, ttl_seconds=60)
            return f"ok:{new_tok}"
        except PlatformError as exc:
            return f"err:{exc.error_code}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _try_renew(), range(4)))

    successes = [r for r in results if r.startswith("ok:")]
    failures = [r for r in results if r.startswith("err:")]
    assert len(successes) == 1
    assert len(failures) == 3


def test_testserver_host_rejected_outside_testing_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic testserver Host must be rejected in non-test environments."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    client = _make_client(tmp_path, app_env="development")
    res = client.get("/health", headers={"Host": "testserver"})
    assert res.status_code == 403
    assert res.json()["error_code"] == "UNTRUSTED_HOST"


def test_sqlite_engine_disposal_is_isolated_by_path(tmp_path: Path) -> None:
    """Disposing one SQLite path must not dispose an unrelated path's engine."""
    path_a = str(tmp_path / "a.db")
    path_b = str(tmp_path / "b.db")
    get_sqlite_session_factory(path_a)
    get_sqlite_session_factory(path_b)
    dispose_sqlite_engine(path_a)
    assert Path(path_a).resolve().as_posix() not in _ACTIVE_ENGINES
    assert Path(path_b).resolve().as_posix() in _ACTIVE_ENGINES
    dispose_sqlite_engine(path_b)


def test_pdf_upload_list_get_and_job_lifecycle(tmp_path: Path) -> None:
    """Verify authenticated PDF upload, canonical metadata, job transitions, and duplicate names."""
    client = _make_client(tmp_path)
    headers, ws_id = _auth_and_workspace(client)

    res1 = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert res1.status_code == 201
    body1 = res1.json()
    DOC_VALIDATOR.validate(body1["document"])
    JOB_VALIDATOR.validate(body1["job"])
    doc_id = body1["document"]["document_id"]
    job_id = body1["job"]["job_id"]
    assert doc_id.startswith("doc_")
    assert body1["document"]["filename"] == "paper.pdf"
    assert body1["document"]["file_size_bytes"] == len(SAMPLE_PDF)
    assert str(tmp_path) not in json.dumps(body1)

    # Duplicate filename creates a distinct document without overwriting the first
    res2 = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("paper.pdf", SAMPLE_PDF + b"\n", "application/pdf")},
    )
    assert res2.status_code == 201
    assert res2.json()["document"]["document_id"] != doc_id

    list_res = client.get(f"/api/v1/workspaces/{ws_id}/documents", headers=headers)
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 2

    get_res = client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["document_id"] == doc_id

    # Valid job transitions: pending -> processing -> ready; invalid: ready -> processing
    t1 = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "processing", "stage": "extracting"},
    )
    assert t1.status_code == 200
    JOB_VALIDATOR.validate(t1.json())
    assert t1.json()["status"] == "processing"

    t2 = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "ready", "stage": "completed"},
    )
    assert t2.status_code == 200
    assert t2.json()["status"] == "ready"

    t_bad = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "processing", "stage": "extracting"},
    )
    assert t_bad.status_code == 409
    ERR_VALIDATOR.validate(t_bad.json())
    assert t_bad.json()["error_code"] == "INVALID_JOB_TRANSITION"


def test_upload_rejects_invalid_files_mime_size_and_paths(tmp_path: Path) -> None:
    """Reject non-PDFs, spoofed MIME, bad magic bytes, empty, oversized, and traversal names."""
    client = _make_client(tmp_path, max_upload_size_bytes=128)
    headers, ws_id = _auth_and_workspace(client)

    # Unauthenticated
    unauth = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        files={"file": ("a.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert unauth.status_code == 401

    # Invalid workspace ID & nonexistent workspace
    assert (
        client.post(
            "/api/v1/workspaces/bad_ws/documents",
            headers=headers,
            files={"file": ("a.pdf", SAMPLE_PDF, "application/pdf")},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/workspaces/ws_0000000000000000/documents",
            headers=headers,
            files={"file": ("a.pdf", SAMPLE_PDF, "application/pdf")},
        ).status_code
        == 404
    )

    # Non-PDF extension, spoofed MIME, bad magic bytes, empty, traversal
    for fname, content, mime, expected_status in [
        ("notes.txt", SAMPLE_PDF, "text/plain", 422),
        ("fake.pdf", SAMPLE_PDF, "text/plain", 422),
        ("badmagic.pdf", b"NOT_A_PDF_HEADER", "application/pdf", 422),
        ("empty.pdf", b"", "application/pdf", 422),
        ("../../evil.pdf", SAMPLE_PDF, "application/pdf", 422),
        ("huge.pdf", b"%PDF-1.4\n" + (b"A" * 200), "application/pdf", 413),
    ]:
        res = client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": (fname, content, mime)},
        )
        assert res.status_code == expected_status, f"Failed for {fname}: {res.text}"
        ERR_VALIDATOR.validate(res.json())


def test_cross_workspace_isolation_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block cross-workspace document/job access and symlinked storage directories."""
    client = _make_client(tmp_path)
    headers, ws1 = _auth_and_workspace(client)
    ws2 = client.post("/api/v1/workspaces", headers=headers, json={"name": "WS2"}).json()[
        "workspace_id"
    ]

    up = client.post(
        f"/api/v1/workspaces/{ws1}/documents",
        headers=headers,
        files={"file": ("isolated.pdf", SAMPLE_PDF, "application/pdf")},
    ).json()
    doc_id = up["document"]["document_id"]
    job_id = up["job"]["job_id"]

    assert client.get(f"/api/v1/workspaces/{ws2}/documents/{doc_id}", headers=headers).status_code == 404
    assert client.get(f"/api/v1/workspaces/{ws2}/jobs/{job_id}", headers=headers).status_code == 404

    # Symlink escape check (works even when Windows restricts os.symlink privilege)
    ws2_dir = resolve_workspace_storage_root(tmp_path / "storage", ws2)
    outside = tmp_path / "outside"
    outside.mkdir()
    docs_link = ws2_dir / "documents"
    try:
        os.symlink(outside, docs_link, target_is_directory=True)
    except OSError:
        docs_link.mkdir(exist_ok=True)
        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "documents")

    sym_res = client.post(
        f"/api/v1/workspaces/{ws2}/documents",
        headers=headers,
        files={"file": ("sym.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert sym_res.status_code == 422
    assert sym_res.json()["error_code"] == "SYMLINK_ESCAPE_DETECTED"


def test_db_failure_cleans_only_new_pdf_preserving_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DB commit failure must remove the new PDF without deleting existing stored files."""
    client = _make_client(tmp_path)
    headers, ws_id = _auth_and_workspace(client)

    ok_res = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("existing.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert ok_res.status_code == 201
    docs_dir = resolve_workspace_storage_root(tmp_path / "storage", ws_id) / "documents"
    existing_files = list(docs_dir.glob("*.pdf"))
    assert len(existing_files) == 1

    from sqlalchemy.orm import Session

    def _failing_commit(self):
        raise RuntimeError("Simulated DB failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)
    fail_res = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("rollback.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert fail_res.status_code == 500
    assert fail_res.json()["error_code"] == "DOCUMENT_PERSISTENCE_FAILED"
    assert list(docs_dir.glob("*.pdf")) == existing_files
    assert list(docs_dir.glob("*.part")) == []


def test_concurrent_pdf_uploads_succeed_without_conflict(tmp_path: Path) -> None:
    """Concurrent PDF uploads into the same workspace produce distinct documents."""
    client = _make_client(tmp_path)
    headers, ws_id = _auth_and_workspace(client)

    def _upload(idx: int) -> tuple[int, str]:
        res = client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": (f"doc_{idx}.pdf", SAMPLE_PDF, "application/pdf")},
        )
        return res.status_code, res.json()["document"]["document_id"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_upload, range(3)))

    assert all(code == 201 for code, _ in results)
    assert len({doc_id for _, doc_id in results}) == 3


@pytest.mark.anyio
async def test_atomic_no_overwrite_and_racing_finalization(tmp_path: Path) -> None:
    """Verify atomic os.link finalization never overwrites and cleans temp files."""
    import asyncio
    import io

    from fastapi import UploadFile

    from backend.app.core.errors import ConflictPlatformError
    from backend.app.storage.local_pdf_storage import (
        resolve_workspace_documents_dir,
        save_pdf_stream,
    )

    client = _make_client(tmp_path)
    _, ws_id = _auth_and_workspace(client)
    docs_dir = resolve_workspace_documents_dir(tmp_path / "storage", ws_id)

    # 1. Simulate race: destination created mid-stream before finalization
    target_path = docs_dir / "doc_race_001_v1.pdf"
    original_bytes = b"%PDF-1.4\n%ORIGINAL\n%%EOF\n"
    new_bytes = b"%PDF-1.4\n%OVERWRITE_ATTEMPT\n%%EOF\n"

    class _RacingUploadFile(UploadFile):
        async def read(self, size: int = -1) -> bytes:
            data = await super().read(size)
            if data and not target_path.exists():
                target_path.write_bytes(original_bytes)
            return data

    racing_file = _RacingUploadFile(filename="race.pdf", file=io.BytesIO(new_bytes))
    with pytest.raises(ConflictPlatformError) as exc_info:
        await save_pdf_stream(
            storage_root=tmp_path / "storage",
            workspace_id=ws_id,
            document_id="doc_race_001",
            document_version=1,
            upload_file=racing_file,
            max_size_bytes=1024 * 1024,
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "DOCUMENT_ALREADY_EXISTS"
    assert target_path.read_bytes() == original_bytes
    assert list(docs_dir.glob("*.part")) == []

    # 2. Two competing concurrent finalizations for the exact same document_id
    async def _attempt(payload: bytes) -> str:
        uf = UploadFile(filename="dup.pdf", file=io.BytesIO(payload))
        try:
            await save_pdf_stream(
                storage_root=tmp_path / "storage",
                workspace_id=ws_id,
                document_id="doc_compete_001",
                document_version=1,
                upload_file=uf,
                max_size_bytes=1024 * 1024,
            )
            return "ok"
        except ConflictPlatformError as exc:
            return exc.error_code

    outcomes = await asyncio.gather(_attempt(original_bytes), _attempt(new_bytes))
    assert sorted(outcomes) == ["DOCUMENT_ALREADY_EXISTS", "ok"]
    assert list(docs_dir.glob("*.part")) == []


def test_job_status_stage_and_error_consistency(tmp_path: Path) -> None:
    """Verify invalid status/stage combinations are rejected and failed jobs sync error."""
    client = _make_client(tmp_path)
    headers, ws_id = _auth_and_workspace(client)

    up = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("job_test.pdf", SAMPLE_PDF, "application/pdf")},
    ).json()
    doc_id = up["document"]["document_id"]
    job_id = up["job"]["job_id"]

    # processing cannot use completed or failed stage (from pending -> processing)
    for bad_stage in ("completed", "failed"):
        res = client.patch(
            f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
            headers=headers,
            json={"status": "processing", "stage": bad_stage},
        )
        assert res.status_code == 422
        assert res.json()["error_code"] == "INVALID_JOB_STAGE"

    # Advance to processing so ready transitions can be tested
    proc_res = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "processing", "stage": "extracting"},
    )
    assert proc_res.status_code == 200

    # ready cannot use queued or extracting stage
    for bad_stage in ("queued", "extracting"):
        res = client.patch(
            f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
            headers=headers,
            json={"status": "ready", "stage": bad_stage},
        )
        assert res.status_code == 422
        assert res.json()["error_code"] == "INVALID_JOB_STAGE"

    # failed requires error details and failed stage
    no_err = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "failed", "stage": "failed"},
    )
    assert no_err.status_code == 422
    assert no_err.json()["error_code"] == "MISSING_JOB_ERROR_DETAIL"

    # Valid failure transition synchronizes document state and error_message
    valid_fail = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={
            "status": "failed",
            "stage": "failed",
            "error": {
                "contract_version": "1.0.0",
                "error_code": "EXTRACTION_FAILED",
                "message": "Corrupt PDF stream.",
                "retryable": False,
            },
        },
    )
    assert valid_fail.status_code == 200
    JOB_VALIDATOR.validate(valid_fail.json())
    assert valid_fail.json()["status"] == "failed"

    doc = client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers).json()
    DOC_VALIDATOR.validate(doc)
    assert doc["processing_state"] == "failed"
    assert doc["error_message"] == "Corrupt PDF stream."


def test_internal_workspace_symlink_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a symlinked documents directory even when its target stays inside the workspace."""
    client = _make_client(tmp_path)
    headers, ws_id = _auth_and_workspace(client)
    ws_dir = resolve_workspace_storage_root(tmp_path / "storage", ws_id)
    internal_target = ws_dir / "internal_target"
    internal_target.mkdir()
    docs_link = ws_dir / "documents"

    try:
        os.symlink(internal_target, docs_link, target_is_directory=True)
    except OSError:
        docs_link.mkdir(exist_ok=True)
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve

        def _fake_is_symlink(self: Path) -> bool:
            if self == docs_link:
                return True
            return orig_is_symlink(self)

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self == docs_link:
                return orig_resolve(internal_target, strict=strict)
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    res = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("internal_sym.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert res.status_code == 422
    assert res.json()["error_code"] == "SYMLINK_ESCAPE_DETECTED"
    ERR_VALIDATOR.validate(res.json())


def test_manual_job_transition_blocked_outside_test_env(tmp_path: Path) -> None:
    """Prevent authenticated clients from forcing job status transitions outside test mode."""
    client = _make_client(tmp_path, app_env="development")
    headers, ws_id = _auth_and_workspace(client)
    up = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("guarded.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    job_id = up.json()["job"]["job_id"]

    blocked = client.patch(
        f"/api/v1/workspaces/{ws_id}/jobs/{job_id}",
        headers=headers,
        json={"status": "processing", "stage": "extracting"},
    )
    assert blocked.status_code == 403
    assert blocked.json()["error_code"] == "JOB_TRANSITION_FORBIDDEN"

    job = client.get(f"/api/v1/workspaces/{ws_id}/jobs/{job_id}", headers=headers).json()
    doc = client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers).json()
    assert job["status"] == "pending"
    assert doc["processing_state"] == "pending"
