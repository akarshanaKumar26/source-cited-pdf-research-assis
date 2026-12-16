"""Focused contract conformance, privacy routing, and security negative tests."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from pydantic import ValidationError as PydanticValidationError
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.errors import PrivacyBoundaryError, ValidationPlatformError
from backend.app.main import create_app
from backend.app.schemas.contracts import (
    AnswerResponse,
    CitationReference,
    DocumentMetadata,
    ErrorResponse,
    EvidenceReference,
    GeneratedClaim,
    LatencyMs,
    ModelMetadata,
    ProcessingJob,
    QuestionRequest,
    VerificationResult,
    WorkspacePrivacyConfig,
)
from backend.app.schemas.validators import validate_answer_response_invariants
from backend.app.synchronization.privacy_boundary import resolve_runtime_target
from local_runtime.configuration.settings import LocalRuntimeSettings
from local_runtime.service.boundary import is_allowed_local_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _load_schema_registry() -> tuple[dict[str, dict], Registry]:
    schemas: dict[str, dict] = {}
    resources: list[tuple[str, Resource]] = []
    for path in sorted(SCHEMAS_DIR.glob("*.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        schemas[path.name] = schema
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return schemas, Registry().with_resources(resources)


SCHEMAS, REGISTRY = _load_schema_registry()


def _assert_matches_schema(schema_name: str, payload: dict) -> None:
    Draft202012Validator(SCHEMAS[schema_name], registry=REGISTRY).validate(payload)


def test_all_prioritized_pydantic_models_conform_to_v1_json_schemas() -> None:
    """Validate serialized Pydantic payloads for all 7 prioritized contracts against JSON Schema."""
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)

    doc = DocumentMetadata(
        document_id="doc_001",
        document_version=1,
        workspace_id="ws_001",
        privacy_mode="local_private",
        filename="paper.pdf",
        mime_type="application/pdf",
        sha256="a" * 64,
        file_size_bytes=1024,
        page_count=5,
        processing_state="ready",
        created_at=now,
    )
    _assert_matches_schema("document_metadata.v1.schema.json", doc.to_contract_dict())

    privacy = WorkspacePrivacyConfig(
        workspace_id="ws_001",
        privacy_mode="cloud_synced",
        sync_consent_granted=True,
        sync_consent_timestamp=now,
    )
    _assert_matches_schema("workspace_privacy_mode.v1.schema.json", privacy.to_contract_dict())

    q_req = QuestionRequest(
        query_id="q_001",
        workspace_id="ws_001",
        privacy_mode="local_private",
        question_text="What is the conclusion?",
    )
    _assert_matches_schema("question_request.v1.schema.json", q_req.to_contract_dict())

    ev = EvidenceReference(
        evidence_id="ev_1",
        document_id="doc_001",
        document_version=1,
        chunk_id="chk_1",
        page_number=1,
        original_text="Verified excerpt.",
    )
    claim = GeneratedClaim(
        claim_id="clm_1",
        claim_text="Verified claim.",
        cited_evidence_ids=["ev_1"],
    )
    ver = VerificationResult(
        claim_id="clm_1",
        state="supported",
        evidence_ids_valid=True,
        checked_evidence_ids=["ev_1"],
        verifier_model_id="test-verifier",
        verification_latency_ms=1.0,
        verifier_failed=False,
    )
    cit = CitationReference(citation_index=1, claim_id="clm_1", evidence=ev)
    _assert_matches_schema("citation_reference.v1.schema.json", cit.to_contract_dict())

    ans = AnswerResponse(
        query_id="q_001",
        workspace_id="ws_001",
        privacy_mode="local_private",
        answer_outcome="answered",
        abstained=False,
        answer_text="Verified claim [1].",
        retained_claims=[claim],
        verifications=[ver],
        citations=[cit],
        model_metadata=ModelMetadata(
            generator_model_id="test-gen",
            verifier_model_id="test-ver",
            embedding_model_id="test-emb",
            prompt_version="v1",
        ),
        latency_ms=LatencyMs(
            retrieval_ms=1.0,
            generation_ms=1.0,
            verification_ms=1.0,
            total_ms=3.0,
        ),
    )
    _assert_matches_schema("answer_response.v1.schema.json", ans.to_contract_dict())

    job = ProcessingJob(
        job_id="job_1",
        document_id="doc_001",
        document_version=1,
        workspace_id="ws_001",
        status="pending",
        stage="queued",
        created_at=now,
    )
    _assert_matches_schema("processing_job.v1.schema.json", job.to_contract_dict())

    err = ErrorResponse(error_code="TEST_ERROR", message="Safe message")
    _assert_matches_schema("error_response.v1.schema.json", err.to_contract_dict())


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.example.com",
        "http://localhost.evil.com:8000",
        "http://127.0.0.1.nip.io:8000",
        "http://evil-localhost:8000",
        "ftp://127.0.0.1:8000",
        "file:///127.0.0.1/tmp",
        "javascript:alert(1)",
    ],
)
def test_local_private_rejects_hosted_deceptive_and_unsupported_urls(bad_url: str) -> None:
    """Reject hosted URLs, deceptive localhost lookalikes, and non-HTTP schemes."""
    settings = Settings()
    local_cfg = WorkspacePrivacyConfig(
        workspace_id="ws_local",
        privacy_mode="local_private",
        sync_consent_granted=False,
        sync_consent_timestamp=None,
    )
    with pytest.raises(PrivacyBoundaryError):
        resolve_runtime_target(local_cfg, settings, requested_target_url=bad_url)


def test_local_runtime_rejects_unexpected_origin_port() -> None:
    """Reject localhost origin on an unapproved port."""
    settings = LocalRuntimeSettings(allowed_origins="http://localhost:3000")
    assert is_allowed_local_origin("http://localhost:3000", settings.origin_list) is True
    assert is_allowed_local_origin("http://localhost:9999", settings.origin_list) is False


def test_cloud_sync_requires_consent_and_timestamp() -> None:
    """Reject cloud_synced without explicit consent or timestamp."""
    with pytest.raises(PydanticValidationError):
        WorkspacePrivacyConfig(
            workspace_id="ws_cloud",
            privacy_mode="cloud_synced",
            sync_consent_granted=False,
            sync_consent_timestamp=None,
        )

    with pytest.raises(PydanticValidationError):
        WorkspacePrivacyConfig(
            workspace_id="ws_cloud",
            privacy_mode="cloud_synced",
            sync_consent_granted=True,
            sync_consent_timestamp=None,
        )


def test_user_cannot_bypass_verification_or_abstention() -> None:
    """Reject both enable_verification and allow_abstention in QuestionRequest."""
    app = create_app()
    client = TestClient(app)

    for forbidden_opt in ("enable_verification", "allow_abstention"):
        res = client.post(
            "/api/v1/questions/validate",
            json={
                "contract_version": "1.0.0",
                "query_id": "q_bypass",
                "workspace_id": "ws_1",
                "privacy_mode": "local_private",
                "question_text": "Test",
                "processing_options": {forbidden_opt: False},
            },
        )
        assert res.status_code == 422
        _assert_matches_schema("error_response.v1.schema.json", res.json())


def test_invalid_contract_payloads_and_invariants_rejected() -> None:
    """Reject invalid sha256, verifier_failed!=insufficient, and inconsistent abstention."""
    with pytest.raises(PydanticValidationError):
        DocumentMetadata(
            document_id="doc_1",
            document_version=1,
            workspace_id="ws_1",
            privacy_mode="local_private",
            filename="a.pdf",
            mime_type="application/pdf",
            sha256="not-a-sha256",
            page_count=1,
            processing_state="ready",
            created_at=datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC),
        )

    with pytest.raises(PydanticValidationError):
        VerificationResult(
            claim_id="c1",
            state="supported",
            evidence_ids_valid=True,
            checked_evidence_ids=["ev_1"],
            verifier_model_id="m1",
            verification_latency_ms=1.0,
            verifier_failed=True,
        )

    inconsistent_answer = AnswerResponse(
        query_id="q1",
        workspace_id="ws1",
        privacy_mode="local_private",
        answer_outcome="abstained",
        abstained=False,
        answer_text="",
        retained_claims=[],
        verifications=[],
        citations=[],
        model_metadata=ModelMetadata(
            generator_model_id="g",
            verifier_model_id="v",
            embedding_model_id="e",
            prompt_version="p",
        ),
        latency_ms=LatencyMs(retrieval_ms=0, generation_ms=0, verification_ms=0, total_ms=0),
    )
    with pytest.raises(ValidationPlatformError):
        validate_answer_response_invariants(inconsistent_answer, authorized_evidence_ids=set())


def test_unhandled_exception_never_leaks_internal_paths_or_secrets() -> None:
    """500 ErrorResponse must redact internal exception messages, paths, and secrets."""
    app = create_app()

    @app.get("/api/v1/_test_internal_crash")
    async def _crash() -> None:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY=secret123 path=C:\\Users\\Admin\\secret.pdf")

    client = TestClient(app, raise_server_exceptions=False)
    res = client.get("/api/v1/_test_internal_crash", headers={"X-Request-ID": "req_123"})
    assert res.status_code == 500
    body = res.json()
    _assert_matches_schema("error_response.v1.schema.json", body)
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert body["request_id"] == "req_123"
    assert "secret123" not in body["message"]
    assert "C:\\Users" not in body["message"]
