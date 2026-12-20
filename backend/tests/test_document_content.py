"""Tests for authenticated PDF content retrieval, security headers, and Range support."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import resolve_workspace_storage_root
from backend.app.main import create_app

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app()
    store = LocalSessionStore()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="test",
        local_sqlite_path=str(tmp_path / "metadata.db"),
        local_storage_dir=str(tmp_path / "storage"),
    )
    app.dependency_overrides[get_session_store] = lambda: store
    return TestClient(app)


def _setup_doc(client: TestClient) -> tuple[dict[str, str], str, str]:
    token = client.post("/api/v1/auth/local-session").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    ws_id = client.post("/api/v1/workspaces", headers=headers, json={"name": "Viewer WS"}).json()[
        "workspace_id"
    ]
    up = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("viewer_sample.pdf", SAMPLE_PDF, "application/pdf")},
    ).json()
    return headers, ws_id, up["document"]["document_id"]


def test_authenticated_pdf_content_headers_and_range(tmp_path: Path) -> None:
    """Verify PDF content streaming, safe headers, no-store caching, and Range requests."""
    client = _make_client(tmp_path)
    headers, ws_id, doc_id = _setup_doc(client)

    res = client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content", headers=headers)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/pdf")
    assert res.headers["content-disposition"] == 'inline; filename="viewer_sample.pdf"'
    assert "no-store" in res.headers["cache-control"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.content == SAMPLE_PDF

    # Byte-range request
    range_res = client.get(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content",
        headers={**headers, "Range": "bytes=0-7"},
    )
    assert range_res.status_code == 206
    assert range_res.content == SAMPLE_PDF[:8]
    assert range_res.headers["content-range"].startswith("bytes 0-7/")

    # HEAD is not registered on @router.get in FastAPI (returns 405 Method Not Allowed)
    head_res = client.head(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content",
        headers=headers,
    )
    assert head_res.status_code == 405
    assert head_res.content == b""

    # Unsatisfiable byte-range request returns 416 Range Not Satisfiable
    unsatisfiable_res = client.get(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content",
        headers={**headers, "Range": "bytes=999999-"},
    )
    assert unsatisfiable_res.status_code == 416
    assert unsatisfiable_res.headers["content-range"] == f"bytes */{len(SAMPLE_PDF)}"


def test_pdf_content_auth_missing_cross_workspace_and_traversal(tmp_path: Path) -> None:
    """Reject unauthenticated, invalid, missing, cross-workspace, and traversal requests."""
    client = _make_client(tmp_path)
    headers, ws1, doc_id = _setup_doc(client)
    ws2 = client.post("/api/v1/workspaces", headers=headers, json={"name": "Other WS"}).json()[
        "workspace_id"
    ]

    # Missing & invalid auth
    assert client.get(f"/api/v1/workspaces/{ws1}/documents/{doc_id}/content").status_code == 401
    assert (
        client.get(
            f"/api/v1/workspaces/{ws1}/documents/{doc_id}/content",
            headers={"Authorization": "Bearer invalid-token-123456"},
        ).status_code
        == 401
    )

    # Missing document & cross-workspace access
    assert (
        client.get(
            f"/api/v1/workspaces/{ws1}/documents/doc_missing_001/content",
            headers=headers,
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/v1/workspaces/{ws2}/documents/{doc_id}/content",
            headers=headers,
        ).status_code
        == 404
    )

    # Path traversal in document_id (URL-encoded backslash or dots)
    assert (
        client.get(
            f"/api/v1/workspaces/{ws1}/documents/..%5Csecret.pdf/content",
            headers=headers,
        ).status_code
        == 422
    )


def test_pdf_content_missing_and_unreadable_stored_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return safe 404/500 ErrorResponse without leaking paths if stored file is missing/unreadable."""
    client = _make_client(tmp_path)
    headers, ws_id, doc_id = _setup_doc(client)

    docs_dir = resolve_workspace_storage_root(tmp_path / "storage", ws_id) / "documents"
    stored_file = next(docs_dir.glob("*.pdf"))

    # Simulate unreadable file
    orig_open = Path.open

    def _deny_open(self: Path, *args, **kwargs):
        if self == stored_file:
            raise PermissionError("Simulated permission denied")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _deny_open)
    unreadable = client.get(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content",
        headers=headers,
    )
    assert unreadable.status_code == 500
    assert unreadable.json()["error_code"] == "STORED_FILE_UNREADABLE"
    assert str(tmp_path) not in json.dumps(unreadable.json())

    # Simulate missing file on disk
    monkeypatch.undo()
    stored_file.unlink()
    missing = client.get(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content",
        headers=headers,
    )
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "STORED_FILE_NOT_FOUND"
    assert str(tmp_path) not in json.dumps(missing.json())
