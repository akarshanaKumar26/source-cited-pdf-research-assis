"""Phase 1 cross-module integration tests (platform <-> intelligence <-> v1.0.0 schemas)."""

import json
import socket
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_intelligence_adapter
from backend.app.core.errors import PrivacyBoundaryError, ProviderUnavailableError
from backend.app.main import app
from backend.app.schemas.contracts import AnswerResponse as PlatformAnswerResponse
from backend.app.schemas.contracts import DocumentMetadata as PlatformDocumentMetadata
from backend.app.schemas.contracts import ErrorResponse as PlatformErrorResponse
from backend.app.schemas.contracts import ProcessingJob as PlatformProcessingJob
from backend.app.schemas.contracts import QuestionRequest as PlatformQuestionRequest
from backend.app.schemas.contracts import WorkspacePrivacyConfig as PlatformWorkspacePrivacyConfig
from backend.app.services.cross_module_test_bridge import (
    CrossModuleDeterministicBridge,
    map_intelligence_error_to_platform,
)
from backend.app.services.intelligence_boundary import DocumentIngestionRequest
from backend.app.synchronization.privacy_boundary import resolve_runtime_target
from intelligence.pipeline.contracts import AnswerResponse as IntelAnswerResponse
from intelligence.pipeline.contracts import DocumentMetadata as IntelDocumentMetadata
from intelligence.pipeline.contracts import ErrorResponse as IntelErrorResponse
from intelligence.pipeline.contracts import ProcessingJob as IntelProcessingJob
from intelligence.pipeline.contracts import QuestionRequest as IntelQuestionRequest
from intelligence.pipeline.contracts import WorkspacePrivacyConfig as IntelWorkspacePrivacyConfig
from intelligence.pipeline.contracts import validate_verified_answer
from intelligence.pipeline.errors import ContractValidationError as IntelContractValidationError
from intelligence.pipeline.errors import ExtractionError as IntelExtractionError
from intelligence.pipeline.errors import (
    InvalidEvidenceReferenceError as IntelInvalidEvidenceReferenceError,
)
from intelligence.pipeline.errors import (
    NotImplementedCapabilityError as IntelNotImplementedCapabilityError,
)
from intelligence.pipeline.errors import ProviderUnavailableError as IntelProviderUnavailableError
from intelligence.testing import build_synthetic_answer_response

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _schema_validator(schema_filename: str) -> Draft202012Validator:
    resources = []
    target = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == schema_filename:
            target = data
    assert target is not None
    return Draft202012Validator(target, registry=Registry().with_resources(resources))


def test_cross_module_contract_round_trips_against_canonical_schemas() -> None:
    """Verify platform <-> intelligence Pydantic conversion and v1.0.0 JSON Schema conformance."""
    now = datetime(2026, 12, 16, 8, 0, 0, tzinfo=UTC)

    # QuestionRequest: platform -> intelligence -> schema
    p_req = PlatformQuestionRequest(
        query_id="qry_int_1",
        workspace_id="ws_int_1",
        privacy_mode="local_private",
        question_text="Where do embeddings execute?",
    )
    i_req = IntelQuestionRequest.model_validate(p_req.to_contract_dict())
    _schema_validator("question_request.v1.schema.json").validate(i_req.to_contract_dict())

    # AnswerResponse (including CitationReference, GeneratedClaim, VerificationResult)
    i_ans = build_synthetic_answer_response("partial_answer", request=i_req)
    p_ans = PlatformAnswerResponse.model_validate(i_ans.to_contract_dict())
    _schema_validator("answer_response.v1.schema.json").validate(p_ans.to_contract_dict())
    i_roundtrip = IntelAnswerResponse.model_validate(p_ans.to_contract_dict())
    assert i_roundtrip.answer_outcome == "partially_answered"

    # DocumentMetadata
    i_doc = IntelDocumentMetadata(
        document_id="doc_int_1",
        document_version=2,
        workspace_id="ws_int_1",
        privacy_mode="local_private",
        filename="sample.pdf",
        mime_type="application/pdf",
        sha256="b" * 64,
        page_count=4,
        processing_state="ready",
        created_at=now,
    )
    p_doc = PlatformDocumentMetadata.model_validate(i_doc.to_contract_dict())
    _schema_validator("document_metadata.v1.schema.json").validate(p_doc.to_contract_dict())

    # WorkspacePrivacyConfig
    p_priv = PlatformWorkspacePrivacyConfig(
        workspace_id="ws_cloud_1",
        privacy_mode="cloud_synced",
        sync_consent_granted=True,
        sync_consent_timestamp=now,
    )
    i_priv = IntelWorkspacePrivacyConfig.model_validate(p_priv.to_contract_dict())
    _schema_validator("workspace_privacy_mode.v1.schema.json").validate(i_priv.to_contract_dict())

    # ProcessingJob & ErrorResponse
    i_err = IntelErrorResponse(error_code="SAMPLE_ERROR", message="Safe error", retryable=False)
    p_err = PlatformErrorResponse.model_validate(i_err.to_contract_dict())
    _schema_validator("error_response.v1.schema.json").validate(p_err.to_contract_dict())

    p_job = PlatformProcessingJob(
        job_id="job_1",
        document_id="doc_int_1",
        document_version=2,
        workspace_id="ws_int_1",
        status="failed",
        stage="failed",
        error=p_err,
        created_at=now,
    )
    i_job = IntelProcessingJob.model_validate(p_job.to_contract_dict())
    _schema_validator("processing_job.v1.schema.json").validate(i_job.to_contract_dict())


def test_extraction_only_integration_without_embeddings() -> None:
    """Verify platform invokes Phase 2 extract_and_chunk without embeddings and owns ProcessingJob."""
    bridge = CrossModuleDeterministicBridge(app_env="development")
    req = DocumentIngestionRequest(
        workspace_id="ws_local_1",
        document_id="doc_ext_001",
        document_version=3,
        privacy_mode="local_private",
        filename="synthetic_doc.pdf",
        mime_type="application/pdf",
        sha256="c" * 64,
    )
    pages, chunks, job = bridge.extract_and_chunk(Path("internal_safe_dir/synthetic_doc.pdf"), req)
    assert len(pages) == 1
    assert len(chunks) == 1
    assert pages[0].document_id == "doc_ext_001"
    assert pages[0].document_version == 3
    assert chunks[0].document_id == "doc_ext_001"
    assert chunks[0].document_version == 3
    assert job.status == "ready"
    assert job.stage == "completed"
    _schema_validator("page_extraction.v1.schema.json").validate(pages[0].to_contract_dict())
    _schema_validator("text_chunk.v1.schema.json").validate(chunks[0].to_contract_dict())
    _schema_validator("processing_job.v1.schema.json").validate(job.to_contract_dict())


def test_qa_preview_scenarios_via_cross_module_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all 8 QA scenarios through FastAPI /api/v1/questions/preview with no network calls."""

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Unexpected external network connection during synthetic QA")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    bridge = CrossModuleDeterministicBridge(app_env="development")
    app.dependency_overrides[get_intelligence_adapter] = lambda: bridge
    answer_validator = _schema_validator("answer_response.v1.schema.json")
    error_validator = _schema_validator("error_response.v1.schema.json")

    try:
        client = TestClient(app)
        base_payload = {
            "contract_version": "1.0.0",
            "query_id": "qry_bridge_1",
            "workspace_id": "ws_local_1",
            "privacy_mode": "local_private",
        }

        # 1-5: Supported, Partial, Insufficient, Contradicted, Full Abstention
        for question, expected_outcome, expected_abstained in [
            ("Supported claim check?", "answered", False),
            ("Partial answer check?", "partially_answered", False),
            ("Insufficient evidence check?", "abstained", True),
            ("Contradict evidence check?", "abstained", True),
            ("Abstain check?", "abstained", True),
        ]:
            res = client.post(
                "/api/v1/questions/preview",
                json={**base_payload, "question_text": question},
            )
            assert res.status_code == 200
            assert res.headers["X-Intelligence-Provider"] == "cross_module_deterministic_test_bridge"
            assert res.headers["X-Intelligence-Is-Mock"] == "true"
            body = res.json()
            answer_validator.validate(body)
            assert body["answer_outcome"] == expected_outcome
            assert body["abstained"] is expected_abstained

        # 6: Invalid evidence reference -> 403 ErrorResponse
        res_ev = client.post(
            "/api/v1/questions/preview",
            json={**base_payload, "question_text": "Trigger invalid_evidence"},
        )
        assert res_ev.status_code == 403
        error_validator.validate(res_ev.json())
        assert res_ev.json()["error_code"] == "UNAUTHORIZED_EVIDENCE_REFERENCE"

        # 7: Provider unavailable -> 503 ErrorResponse
        res_unavail = client.post(
            "/api/v1/questions/preview",
            json={**base_payload, "question_text": "Trigger unavailable"},
        )
        assert res_unavail.status_code == 503
        error_validator.validate(res_unavail.json())
        assert res_unavail.json()["error_code"] == "INTELLIGENCE_PROVIDER_UNAVAILABLE"

        # 8: Invalid request -> 422 ErrorResponse
        res_bad = client.post(
            "/api/v1/questions/preview",
            json={**base_payload, "question_text": "Trigger invalid_request"},
        )
        assert res_bad.status_code == 422
        error_validator.validate(res_bad.json())
        assert res_bad.json()["error_code"] == "INVALID_QUESTION_INPUT"
    finally:
        app.dependency_overrides.clear()


def test_production_forbids_cross_module_test_bridge() -> None:
    """Ensure test bridge cannot be instantiated when app_env is production."""
    with pytest.raises(ProviderUnavailableError, match="forbidden in production"):
        CrossModuleDeterministicBridge(app_env="production")


def test_authorization_scope_and_missing_context_enforcement() -> None:
    """Verify intelligence validators reject out-of-scope, wrong-version, and missing auth context."""
    i_ans = build_synthetic_answer_response("supported_claim")
    trusted = {c.evidence.evidence_id: c.evidence for c in i_ans.citations}

    # Missing authorization context (empty authorized_evidence_ids) must reject citations
    with pytest.raises(IntelInvalidEvidenceReferenceError):
        validate_verified_answer(i_ans, authorized_evidence_ids=set())

    # Out-of-scope document_id
    with pytest.raises(IntelInvalidEvidenceReferenceError, match="unauthorized document_id"):
        validate_verified_answer(
            i_ans,
            authorized_evidence_ids={"ev_synth_001"},
            trusted_evidence_by_id=trusted,
            authorized_document_ids={"doc_other"},
        )

    # Incorrect document_version
    with pytest.raises(IntelInvalidEvidenceReferenceError, match="mismatched document_version"):
        validate_verified_answer(
            i_ans,
            authorized_evidence_ids={"ev_synth_001"},
            trusted_evidence_by_id=trusted,
            authorized_document_ids={"doc_synth_001"},
            expected_document_versions={"doc_synth_001": 99},
        )


def test_privacy_routing_and_error_translation_safety() -> None:
    """Verify privacy boundary enforcement and safe ErrorResponse mapping without leaks."""
    settings = Settings(app_env="development")
    local_cfg = PlatformWorkspacePrivacyConfig(
        workspace_id="ws_1",
        privacy_mode="local_private",
        sync_consent_granted=False,
    )
    with pytest.raises(PrivacyBoundaryError):
        resolve_runtime_target(local_cfg, settings, requested_target_url="https://supabase.co")

    for exc, expected_code, expected_status in [
        (IntelNotImplementedCapabilityError("embeddings"), "CAPABILITY_NOT_IMPLEMENTED", 503),
        (IntelProviderUnavailableError("ollama", "down"), "INTELLIGENCE_PROVIDER_UNAVAILABLE", 503),
        (IntelContractValidationError("bad"), "CONTRACT_VALIDATION_FAILED", 422),
        (IntelInvalidEvidenceReferenceError("bad ev"), "UNAUTHORIZED_EVIDENCE_REFERENCE", 403),
        (IntelExtractionError("C:\\secret\\path.pdf corrupt"), "PDF_EXTRACTION_FAILED", 422),
    ]:
        mapped = map_intelligence_error_to_platform(exc)
        err = mapped.to_error_response(request_id="req_test")
        _schema_validator("error_response.v1.schema.json").validate(err.to_contract_dict())
        assert mapped.status_code == expected_status
        assert err.error_code == expected_code
        assert "C:\\secret" not in err.message
