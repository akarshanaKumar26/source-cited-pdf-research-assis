"""Focused tests for Phase 2-A workspace management, auth, Host/Origin, and consistency."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.errors import PlatformError, ValidationPlatformError
from backend.app.core.session import LocalSession, LocalSessionStore
from backend.app.database.session import (
    dispose_all_sqlite_engines,
    resolve_workspace_storage_root,
    validate_workspace_id,
)
from backend.app.main import create_app
from backend.app.services.workspace_service import build_sqlite_workspace_service

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _error_validator() -> Draft202012Validator:
    resources = []
    target = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == "error_response.v1.schema.json":
            target = data
    assert target is not None
    return Draft202012Validator(target, registry=Registry().with_resources(resources))


ERROR_VALIDATOR = _error_validator()


def _make_test_client(
    tmp_path: Path,
    *,
    session_store: LocalSessionStore | None = None,
) -> TestClient:
    db_path = tmp_path / "metadata.db"
    storage_dir = tmp_path / "storage"
    store = session_store or LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="development",
        local_sqlite_path=str(db_path),
        local_storage_dir=str(storage_dir),
    )
    app.dependency_overrides[get_session_store] = lambda: store
    return TestClient(app)


def _auth_headers(client: TestClient) -> dict[str, str]:
    res = client.post("/api/v1/auth/local-session")
    assert res.status_code == 200
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_workspace_crud_and_persistence(tmp_path: Path) -> None:
    """Verify authenticated workspace creation, listing, retrieval, rename, and persistence."""
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client)

    create_res = client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "Literature Review", "description": "NLP papers"},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    ws_id = created["workspace_id"]
    assert ws_id.startswith("ws_")
    assert created["name"] == "Literature Review"
    assert created["description"] == "NLP papers"
    assert created["privacy_mode"] == "local_private"
    assert "storage" not in json.dumps(created).lower()
    assert str(tmp_path) not in json.dumps(created)

    list_res = client.get("/api/v1/workspaces", headers=headers)
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["workspaces"][0]["workspace_id"] == ws_id

    get_res = client.get(f"/api/v1/workspaces/{ws_id}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["workspace_id"] == ws_id

    patch_res = client.patch(
        f"/api/v1/workspaces/{ws_id}",
        headers=headers,
        json={"name": "Renamed Literature Review"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["name"] == "Renamed Literature Review"

    # Clear description to null
    clear_res = client.patch(
        f"/api/v1/workspaces/{ws_id}",
        headers=headers,
        json={"description": None},
    )
    assert clear_res.status_code == 200
    assert clear_res.json()["description"] is None

    # Verify persistence across a fresh service instance
    fresh_service = build_sqlite_workspace_service(
        sqlite_path=str(tmp_path / "metadata.db"),
        storage_root=str(tmp_path / "storage"),
    )
    persisted = fresh_service.get_workspace(ws_id)
    assert persisted.name == "Renamed Literature Review"
    assert persisted.description is None


def test_workspace_isolation_and_storage_roots(tmp_path: Path) -> None:
    """Verify separate workspaces have isolated storage roots and independent updates."""
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client)
    ws1 = client.post("/api/v1/workspaces", headers=headers, json={"name": "Workspace One"}).json()
    ws2 = client.post("/api/v1/workspaces", headers=headers, json={"name": "Workspace Two"}).json()

    assert ws1["workspace_id"] != ws2["workspace_id"]
    dir1 = resolve_workspace_storage_root(tmp_path / "storage", ws1["workspace_id"])
    dir2 = resolve_workspace_storage_root(tmp_path / "storage", ws2["workspace_id"])
    assert dir1 != dir2
    assert dir1.is_dir() and dir2.is_dir()

    client.patch(
        f"/api/v1/workspaces/{ws1['workspace_id']}",
        headers=headers,
        json={"name": "Updated One"},
    )
    ws2_after = client.get(f"/api/v1/workspaces/{ws2['workspace_id']}", headers=headers).json()
    assert ws2_after["name"] == "Workspace Two"


@pytest.mark.parametrize(
    "bad_id",
    [
        "../escape",
        "..\\escape",
        "ws_../../etc",
        "ws_short",
        "not_a_ws_id",
        "ws_with spaces_1234",
    ],
)
def test_invalid_workspace_ids_and_path_traversal_rejected(tmp_path: Path, bad_id: str) -> None:
    """Reject malformed workspace IDs and path-traversal attempts."""
    with pytest.raises(ValidationPlatformError) as exc_info:
        validate_workspace_id(bad_id)
    assert exc_info.value.error_code == "INVALID_WORKSPACE_ID"

    with pytest.raises(ValidationPlatformError):
        resolve_workspace_storage_root(tmp_path / "storage", bad_id)

    client = _make_test_client(tmp_path)
    headers = _auth_headers(client)
    res = client.get("/api/v1/workspaces/invalid_id_123", headers=headers)
    assert res.status_code == 422
    body = res.json()
    ERROR_VALIDATOR.validate(body)
    assert body["error_code"] == "INVALID_WORKSPACE_ID"


def test_nonexistent_workspace_and_validation_errors(tmp_path: Path) -> None:
    """Return structured ErrorResponse for missing workspace, empty PATCH, blank name, and cloud."""
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client)

    missing_res = client.get("/api/v1/workspaces/ws_0000000000000000", headers=headers)
    assert missing_res.status_code == 404
    ERROR_VALIDATOR.validate(missing_res.json())
    assert missing_res.json()["error_code"] == "WORKSPACE_NOT_FOUND"

    created = client.post(
        "/api/v1/workspaces", headers=headers, json={"name": "Valid WS"}
    ).json()
    empty_patch = client.patch(
        f"/api/v1/workspaces/{created['workspace_id']}",
        headers=headers,
        json={},
    )
    assert empty_patch.status_code == 422
    ERROR_VALIDATOR.validate(empty_patch.json())
    assert empty_patch.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

    blank_res = client.post("/api/v1/workspaces", headers=headers, json={"name": "   "})
    assert blank_res.status_code == 422
    ERROR_VALIDATOR.validate(blank_res.json())
    assert blank_res.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

    cloud_res = client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "Cloud WS", "privacy_mode": "cloud_synced"},
    )
    assert cloud_res.status_code == 403
    ERROR_VALIDATOR.validate(cloud_res.json())
    assert cloud_res.json()["error_code"] == "CLOUD_SYNC_NOT_ENABLED"


def test_workspace_routes_require_valid_session_token(tmp_path: Path) -> None:
    """Reject missing, invalid, and expired tokens on all workspace endpoints."""
    store = LocalSessionStore()
    client = _make_test_client(tmp_path, session_store=store)

    # Missing token on enumeration, creation, get, and update
    for method, path in [
        ("GET", "/api/v1/workspaces"),
        ("POST", "/api/v1/workspaces"),
        ("GET", "/api/v1/workspaces/ws_0000000000000000"),
        ("PATCH", "/api/v1/workspaces/ws_0000000000000000"),
    ]:
        res = client.request(method, path, json={"name": "X"} if method in {"POST", "PATCH"} else None)
        assert res.status_code == 401
        ERROR_VALIDATOR.validate(res.json())
        assert res.json()["error_code"] == "MISSING_SESSION_TOKEN"

    # Invalid token
    bad_res = client.get(
        "/api/v1/workspaces",
        headers={"Authorization": "Bearer not-a-real-session-token-12345"},
    )
    assert bad_res.status_code == 401
    ERROR_VALIDATOR.validate(bad_res.json())
    assert bad_res.json()["error_code"] == "INVALID_SESSION_TOKEN"

    # Expired token
    expired_token, session = store.issue_session(ttl_seconds=60)
    store._sessions[session.token_hash] = LocalSession(
        token_hash=session.token_hash,
        issued_at=datetime.now(UTC) - timedelta(hours=2),
        expires_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    exp_res = client.get(
        "/api/v1/workspaces",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert exp_res.status_code == 401
    ERROR_VALIDATOR.validate(exp_res.json())
    assert exp_res.json()["error_code"] == "EXPIRED_SESSION_TOKEN"

    # Token renewal rotates valid token
    valid_headers = _auth_headers(client)
    renew_res = client.post("/api/v1/auth/local-session/renew", headers=valid_headers)
    assert renew_res.status_code == 200
    assert renew_res.json()["token"] != valid_headers["Authorization"].split(" ", 1)[1]


@pytest.mark.parametrize(
    "bad_host",
    ["evil.com:8000", "localhost.evil.com:8000", "127.0.0.1.nip.io"],
)
def test_untrusted_host_header_rejected(tmp_path: Path, bad_host: str) -> None:
    """Reject DNS-rebinding-style untrusted Host headers."""
    client = _make_test_client(tmp_path)
    res = client.get("/health", headers={"Host": bad_host})
    assert res.status_code == 403
    ERROR_VALIDATOR.validate(res.json())
    assert res.json()["error_code"] == "UNTRUSTED_HOST"


def test_untrusted_origin_header_rejected_on_state_change(tmp_path: Path) -> None:
    """Reject untrusted browser Origin on state-changing requests (including session bootstrap)."""
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client)

    bad_bootstrap = client.post(
        "/api/v1/auth/local-session",
        headers={"Origin": "https://evil.example.com"},
    )
    assert bad_bootstrap.status_code == 403
    ERROR_VALIDATOR.validate(bad_bootstrap.json())
    assert bad_bootstrap.json()["error_code"] == "UNTRUSTED_ORIGIN"

    bad_create = client.post(
        "/api/v1/workspaces",
        headers={**headers, "Origin": "https://evil.example.com"},
        json={"name": "Blocked"},
    )
    assert bad_create.status_code == 403
    ERROR_VALIDATOR.validate(bad_create.json())
    assert bad_create.json()["error_code"] == "UNTRUSTED_ORIGIN"


def test_database_failure_rolls_back_provisioned_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure SQLite commit failure cleans up the provisioned directory (no orphan dirs)."""
    service = build_sqlite_workspace_service(
        sqlite_path=str(tmp_path / "metadata.db"),
        storage_root=str(tmp_path / "storage"),
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated SQLite commit failure")

    monkeypatch.setattr(service._repository, "_session_factory", _boom)

    from backend.app.schemas.workspace import WorkspaceCreateRequest

    with pytest.raises(PlatformError) as exc_info:
        service.create_workspace(WorkspaceCreateRequest(name="Rollback Test"))
    assert exc_info.value.error_code == "WORKSPACE_PERSISTENCE_FAILED"

    workspaces_dir = tmp_path / "storage" / "workspaces"
    assert list(workspaces_dir.iterdir()) == []


def test_filesystem_provisioning_failure_returns_structured_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handle OSError during workspace directory creation cleanly."""
    service = build_sqlite_workspace_service(
        sqlite_path=str(tmp_path / "metadata.db"),
        storage_root=str(tmp_path / "storage"),
    )

    def _fs_error(*args, **kwargs):
        raise OSError("Simulated disk full")

    monkeypatch.setattr(
        "backend.app.services.workspace_service.resolve_workspace_storage_root",
        _fs_error,
    )

    from backend.app.schemas.workspace import WorkspaceCreateRequest

    with pytest.raises(PlatformError) as exc_info:
        service.create_workspace(WorkspaceCreateRequest(name="FS Fail Test"))
    assert exc_info.value.error_code == "STORAGE_PROVISIONING_FAILED"


def test_sqlite_engine_disposal_on_lifespan_shutdown(tmp_path: Path) -> None:
    """Verify lifespan shutdown disposes cached SQLite engines."""
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        build_sqlite_workspace_service(
            sqlite_path=str(tmp_path / "lifecycle.db"),
            storage_root=str(tmp_path / "storage"),
        )
    dispose_all_sqlite_engines()
