"""API tests for P2-D-2 Stage 1 workspace-scoped conversation endpoints."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_intelligence_adapter,
    get_session_store,
)
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import get_sqlite_session_factory, resolve_workspace_storage_root
from backend.app.main import create_app
from backend.app.models.conversation import ConversationMessageRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.schemas.contracts import AnswerResponse
from backend.app.schemas.validators import validate_answer_response_invariants
from backend.app.services.test_intelligence_adapter import DeterministicTestIntelligenceAdapter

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


ERR_VALIDATOR = _schema_validator("error_response.v1.schema.json")
ANSWER_VALIDATOR = _schema_validator("answer_response.v1.schema.json")


def _make_client(tmp_path: Path) -> tuple[TestClient, str]:
    db_path = tmp_path / "metadata.db"
    storage_dir = tmp_path / "storage"
    store = LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="test",
        local_sqlite_path=str(db_path),
        local_storage_dir=str(storage_dir),
        intelligence_provider_mode="disabled",
    )
    app.dependency_overrides[get_session_store] = lambda: store
    return TestClient(app), str(db_path)


def _auth_headers(client: TestClient) -> dict[str, str]:
    token_res = client.post("/api/v1/auth/local-session")
    assert token_res.status_code == 200
    token = token_res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _create_workspace(client: TestClient, headers: dict[str, str], name: str = "WS") -> str:
    res = client.post("/api/v1/workspaces", headers=headers, json={"name": name})
    assert res.status_code == 201
    return res.json()["workspace_id"]


def test_conversation_endpoints_require_valid_session_auth(tmp_path: Path) -> None:
    """Reject missing and invalid Bearer tokens across all conversation endpoints."""
    client, _ = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers)

    unauth_cases = [
        ("POST", f"/api/v1/workspaces/{ws_id}/conversations", {"title": "Test"}),
        ("GET", f"/api/v1/workspaces/{ws_id}/conversations", None),
        ("GET", f"/api/v1/workspaces/{ws_id}/conversations/conv_12345678", None),
        ("DELETE", f"/api/v1/workspaces/{ws_id}/conversations/conv_12345678", None),
        ("POST", f"/api/v1/workspaces/{ws_id}/conversations/conv_12345678/messages", {"content": "Hi"}),
    ]
    for method, url, body in unauth_cases:
        missing = client.request(method, url, json=body)
        assert missing.status_code == 401
        assert missing.json()["error_code"] == "MISSING_SESSION_TOKEN"

        invalid = client.request(
            method, url, headers={"Authorization": "Bearer invalid-token-123"}, json=body
        )
        assert invalid.status_code == 401
        assert invalid.json()["error_code"] == "INVALID_SESSION_TOKEN"


def test_conversation_crud_ordering_and_qa_unavailable_question_flow(tmp_path: Path) -> None:
    """Verify conversation CRUD, message ordering, and honest QA-unavailable question persistence."""
    client, _ = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers, "Research Workspace")

    # Reject blank title
    blank = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "   "},
    )
    assert blank.status_code == 422

    # Create conversations
    c1 = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "  First Paper  "},
    )
    assert c1.status_code == 201
    c1_data = c1.json()
    assert c1_data["conversation_id"].startswith("conv_")
    assert c1_data["workspace_id"] == ws_id
    assert c1_data["title"] == "First Paper"

    c2 = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "Second Paper"},
    )
    assert c2.status_code == 201

    # List conversations
    listed = client.get(f"/api/v1/workspaces/{ws_id}/conversations", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 2
    assert len(listed.json()["conversations"]) == 2

    conv_id = c1_data["conversation_id"]

    # Submit user questions when QA is unavailable
    q1 = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "  What is the primary methodology?  "},
    )
    assert q1.status_code == 201
    q1_data = q1.json()
    assert q1_data["user_message"]["role"] == "user"
    assert q1_data["user_message"]["content"] == "What is the primary methodology?"
    assert q1_data["assistant_message"] is None
    assert q1_data["qa_available"] is False
    assert q1_data["qa_error"] is not None
    assert q1_data["qa_error"]["error_code"] == "INTELLIGENCE_PROVIDER_UNAVAILABLE"
    ERR_VALIDATOR.validate(q1_data["qa_error"])

    q2 = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "What are the limitations?"},
    )
    assert q2.status_code == 201
    assert q2.json()["qa_available"] is False

    # Detail retrieval confirms chronological user messages and zero fake assistant messages
    detail = client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers)
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "user"]
    assert [m["content"] for m in messages] == [
        "What is the primary methodology?",
        "What are the limitations?",
    ]


def test_reject_client_assistant_role_and_answer_payload_injection(tmp_path: Path) -> None:
    """Reject HTTP attempts to inject assistant roles, answer payloads, or blank questions."""
    client, _ = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers)
    conv_id = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "Security Check"},
    ).json()["conversation_id"]

    role_inj = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"role": "assistant", "content": "Injected assistant reply"},
    )
    assert role_inj.status_code == 422
    assert role_inj.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

    payload_inj = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Question", "answer_payload": {"abstained": True}},
    )
    assert payload_inj.status_code == 422
    assert payload_inj.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

    blank_q = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "   "},
    )
    assert blank_q.status_code == 422

    detail = client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["messages"] == []


def test_cross_workspace_isolation_and_cloud_synced_rejection(tmp_path: Path) -> None:
    """Enforce 404 cross-workspace isolation and 403 CLOUD_SYNC_NOT_ENABLED."""
    client, db_path = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws1 = _create_workspace(client, headers, "WS1")
    ws2 = _create_workspace(client, headers, "WS2")

    conv1 = client.post(
        f"/api/v1/workspaces/{ws1}/conversations",
        headers=headers,
        json={"title": "WS1 Private Conv"},
    ).json()["conversation_id"]

    assert (
        client.get(f"/api/v1/workspaces/{ws2}/conversations/{conv1}", headers=headers).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/workspaces/{ws2}/conversations/{conv1}/messages",
            headers=headers,
            json={"content": "Cross-workspace probe"},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/v1/workspaces/{ws2}/conversations/{conv1}", headers=headers
        ).status_code
        == 404
    )
    # Original conversation remains intact
    assert (
        client.get(f"/api/v1/workspaces/{ws1}/conversations/{conv1}", headers=headers).status_code
        == 200
    )

    # Cloud-synced workspace rejected with 403 CLOUD_SYNC_NOT_ENABLED
    session_factory = get_sqlite_session_factory(db_path)
    now = datetime.now(UTC)
    cloud_ws_id = "ws_cloudsync_api01"
    with session_factory() as session:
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

    for method, path, body in [
        ("POST", f"/api/v1/workspaces/{cloud_ws_id}/conversations", {"title": "Blocked"}),
        ("GET", f"/api/v1/workspaces/{cloud_ws_id}/conversations", None),
        ("GET", f"/api/v1/workspaces/{cloud_ws_id}/conversations/{conv1}", None),
        ("DELETE", f"/api/v1/workspaces/{cloud_ws_id}/conversations/{conv1}", None),
        (
            "POST",
            f"/api/v1/workspaces/{cloud_ws_id}/conversations/{conv1}/messages",
            {"content": "Blocked"},
        ),
    ]:
        res = client.request(method, path, headers=headers, json=body)
        assert res.status_code == 403
        assert res.json()["error_code"] == "CLOUD_SYNC_NOT_ENABLED"


def test_conversation_deletion_cascades_and_preserves_source_pdfs(tmp_path: Path) -> None:
    """Deleting a conversation cascades messages while preserving workspace PDFs and jobs."""
    client, db_path = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers, "Docs & Convs")

    up = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("source.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    job_id = up.json()["job"]["job_id"]

    conv_id = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "Temp Discussion"},
    ).json()["conversation_id"]
    client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Summarize source.pdf"},
    )

    deleted = client.delete(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers)
    assert deleted.status_code == 204
    assert deleted.content == b""

    assert (
        client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers).status_code
        == 404
    )

    # Zero orphan message rows in SQLite
    session_factory = get_sqlite_session_factory(db_path)
    with session_factory() as session:
        msg_count = session.scalar(
            select(func.count())
            .select_from(ConversationMessageRecord)
            .where(ConversationMessageRecord.conversation_id == conv_id)
        )
        assert msg_count == 0

    # Source PDF metadata, job, and file content remain intact
    assert client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}", headers=headers).status_code == 200
    assert client.get(f"/api/v1/workspaces/{ws_id}/jobs/{job_id}", headers=headers).status_code == 200
    pdf_content = client.get(
        f"/api/v1/workspaces/{ws_id}/documents/{doc_id}/content", headers=headers
    )
    assert pdf_content.status_code == 200
    assert pdf_content.content == SAMPLE_PDF
    docs_dir = resolve_workspace_storage_root(tmp_path / "storage", ws_id) / "documents"
    assert len(list(docs_dir.glob("*.pdf"))) == 1


def test_host_origin_cors_delete_preflight_and_delete_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Host/Origin enforcement, DELETE CORS preflight, and delete rollback safety."""
    client, _ = _make_client(tmp_path)
    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers)
    conv_id = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "Rollback & CORS"},
    ).json()["conversation_id"]
    client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Keep me on rollback"},
    )

    # Untrusted Host rejected
    bad_host = client.get(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers={**headers, "Host": "evil.com:8000"},
    )
    assert bad_host.status_code == 403
    assert bad_host.json()["error_code"] == "UNTRUSTED_HOST"

    # Untrusted Origin rejected on state-changing requests
    bad_origin = client.delete(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}",
        headers={**headers, "Origin": "https://evil.example"},
    )
    assert bad_origin.status_code == 403
    assert bad_origin.json()["error_code"] == "UNTRUSTED_ORIGIN"

    # CORS preflight allows DELETE from trusted local origin
    preflight = client.options(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}",
        headers={
            "Origin": "http://127.0.0.1:3000",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert preflight.status_code == 200
    allowed_methods = preflight.headers.get("access-control-allow-methods", "")
    assert "DELETE" in allowed_methods

    # Simulated commit failure during delete rolls back safely
    def _failing_commit(self):
        raise RuntimeError("Simulated SQLite failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)
    failed_del = client.delete(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers
    )
    assert failed_del.status_code == 500
    assert failed_del.json()["error_code"] == "CONVERSATION_PERSISTENCE_FAILED"

    monkeypatch.undo()
    detail = client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers)
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 1


def test_question_submission_with_controlled_test_adapter(tmp_path: Path) -> None:
    """Verify authenticated question submission with a controlled synthetic intelligence adapter."""
    db_path = tmp_path / "metadata.db"
    storage_dir = tmp_path / "storage"
    store = LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="test",
        local_sqlite_path=str(db_path),
        local_storage_dir=str(storage_dir),
        intelligence_provider_mode="disabled",
    )
    app.dependency_overrides[get_session_store] = lambda: store
    app.dependency_overrides[get_intelligence_adapter] = lambda: DeterministicTestIntelligenceAdapter()
    client = TestClient(app)

    headers = _auth_headers(client)
    ws_id = _create_workspace(client, headers, "Controlled Adapter WS")
    conv_id = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=headers,
        json={"title": "Synthetic QA Check"},
    ).json()["conversation_id"]

    res = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "What does the synthetic study find?"},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["qa_available"] is True
    assert body["qa_error"] is None

    user_msg = body["user_message"]
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "What does the synthetic study find?"
    assert user_msg["answer_payload"] is None

    assistant_msg = body["assistant_message"]
    assert assistant_msg is not None
    assert assistant_msg["role"] == "assistant"
    assert "[test fixture]" in assistant_msg["content"].lower()

    payload = assistant_msg["answer_payload"]
    assert payload is not None
    ANSWER_VALIDATOR.validate(payload)
    parsed_answer = AnswerResponse.model_validate(payload)
    assert parsed_answer.workspace_id == ws_id
    assert parsed_answer.abstained is False
    assert len(parsed_answer.retained_claims) >= 1
    assert len(parsed_answer.citations) >= 1
    validate_answer_response_invariants(
        parsed_answer,
        authorized_evidence_ids={c.evidence.evidence_id for c in parsed_answer.citations},
    )

    detail = client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}", headers=headers)
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["message_id"] == user_msg["message_id"]
    assert messages[1]["message_id"] == assistant_msg["message_id"]
    assert messages[1]["answer_payload"]["query_id"] == parsed_answer.query_id
