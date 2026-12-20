"""Focused tests for Phase 2-A workspace management, persistence, isolation, and security."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings
from backend.app.core.errors import ValidationPlatformError
from backend.app.database.session import (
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


def _make_test_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "metadata.db"
    storage_dir = tmp_path / "storage"
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="development",
        local_sqlite_path=str(db_path),
        local_storage_dir=str(storage_dir),
    )
    return TestClient(app)


def test_workspace_crud_and_persistence(tmp_path: Path) -> None:
    """Verify workspace creation, listing, retrieval, rename, and SQLite persistence."""
    client = _make_test_client(tmp_path)

    create_res = client.post(
        "/api/v1/workspaces",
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

    list_res = client.get("/api/v1/workspaces")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["workspaces"][0]["workspace_id"] == ws_id

    get_res = client.get(f"/api/v1/workspaces/{ws_id}")
    assert get_res.status_code == 200
    assert get_res.json()["workspace_id"] == ws_id

    patch_res = client.patch(
        f"/api/v1/workspaces/{ws_id}",
        json={"name": "Renamed Literature Review"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["name"] == "Renamed Literature Review"

    # Verify persistence across a fresh service instance
    fresh_service = build_sqlite_workspace_service(
        sqlite_path=str(tmp_path / "metadata.db"),
        storage_root=str(tmp_path / "storage"),
    )
    persisted = fresh_service.get_workspace(ws_id)
    assert persisted.name == "Renamed Literature Review"


def test_workspace_isolation_and_storage_roots(tmp_path: Path) -> None:
    """Verify separate workspaces have isolated storage roots and independent updates."""
    client = _make_test_client(tmp_path)
    ws1 = client.post("/api/v1/workspaces", json={"name": "Workspace One"}).json()
    ws2 = client.post("/api/v1/workspaces", json={"name": "Workspace Two"}).json()

    assert ws1["workspace_id"] != ws2["workspace_id"]
    dir1 = resolve_workspace_storage_root(tmp_path / "storage", ws1["workspace_id"])
    dir2 = resolve_workspace_storage_root(tmp_path / "storage", ws2["workspace_id"])
    assert dir1 != dir2
    assert dir1.is_dir() and dir2.is_dir()

    client.patch(f"/api/v1/workspaces/{ws1['workspace_id']}", json={"name": "Updated One"})
    ws2_after = client.get(f"/api/v1/workspaces/{ws2['workspace_id']}").json()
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
    res = client.get("/api/v1/workspaces/invalid_id_123")
    assert res.status_code == 422
    body = res.json()
    ERROR_VALIDATOR.validate(body)
    assert body["error_code"] == "INVALID_WORKSPACE_ID"


def test_nonexistent_workspace_and_validation_errors(tmp_path: Path) -> None:
    """Return structured v1.0.0 ErrorResponse for missing workspaces, blank names, and cloud_synced."""
    client = _make_test_client(tmp_path)

    missing_res = client.get("/api/v1/workspaces/ws_0000000000000000")
    assert missing_res.status_code == 404
    ERROR_VALIDATOR.validate(missing_res.json())
    assert missing_res.json()["error_code"] == "WORKSPACE_NOT_FOUND"

    blank_res = client.post("/api/v1/workspaces", json={"name": "   "})
    assert blank_res.status_code == 422
    ERROR_VALIDATOR.validate(blank_res.json())
    assert blank_res.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

    cloud_res = client.post(
        "/api/v1/workspaces",
        json={"name": "Cloud WS", "privacy_mode": "cloud_synced"},
    )
    assert cloud_res.status_code == 403
    ERROR_VALIDATOR.validate(cloud_res.json())
    assert cloud_res.json()["error_code"] == "CLOUD_SYNC_NOT_ENABLED"
