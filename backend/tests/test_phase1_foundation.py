"""Phase 1 tests: typed contracts, error handling, test adapter, and privacy boundaries."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings
from backend.app.core.errors import (
    ConflictPlatformError,
    ProviderUnavailableError,
    ValidationPlatformError,
)
from backend.app.main import create_app
from backend.app.schemas.contracts import ErrorResponse, QuestionRequest, WorkspacePrivacyConfig
from backend.app.schemas.validators import (
    validate_answer_response_invariants,
    validate_processing_job_transition,
)
from backend.app.services.intelligence_boundary import DocumentIngestionRequest
from backend.app.services.test_intelligence_adapter import DeterministicTestIntelligenceAdapter
from backend.app.synchronization.privacy_boundary import resolve_runtime_target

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


def test_question_request_rejects_verification_bypass_and_returns_error_contract() -> None:
    """Reject unknown fields like enable_verification with a v1.0.0 ErrorResponse."""
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/questions/validate",
        json={
            "contract_version": "1.0.0",
            "query_id": "q_001",
            "workspace_id": "ws_001",
            "privacy_mode": "local_private",
            "question_text": "What does the paper conclude?",
            "processing_options": {"enable_verification": False},
        },
    )
    assert response.status_code == 422
    body = response.json()
    _assert_matches_schema("error_response.v1.schema.json", body)
    assert body["error_code"] == "REQUEST_VALIDATION_ERROR"


def test_unconfigured_adapter_returns_503_error_response() -> None:
    """Default unconfigured adapter must fail cleanly with 503 ErrorResponse."""
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/questions/preview",
        json={
            "contract_version": "1.0.0",
            "query_id": "q_002",
            "workspace_id": "ws_001",
            "privacy_mode": "local_private",
            "question_text": "Summarize section 2.",
        },
    )
    assert response.status_code == 503
    body = response.json()
    _assert_matches_schema("error_response.v1.schema.json", body)
    assert body["error_code"] == "INTELLIGENCE_PROVIDER_UNAVAILABLE"


def test_production_forbids_deterministic_test_adapter() -> None:
    """Ensure mock test adapter cannot be enabled in production."""
    with pytest.raises(ValueError, match="production"):
        Settings(app_env="production", intelligence_provider_mode="deterministic_test")


def test_preview_endpoint_with_deterministic_test_adapter_conforms_to_contracts() -> None:
    """Test-only adapter returns contract-conforming answers and honest mock headers."""
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="development",
        intelligence_provider_mode="deterministic_test",
    )
    client = TestClient(app)

    for prompt, expected_outcome, expected_abstained in [
        ("Explain claim verification.", "answered", False),
        ("Give a partial summary.", "partially_answered", False),
        ("Please abstain on missing data.", "abstained", True),
    ]:
        res = client.post(
            "/api/v1/questions/preview",
            json={
                "contract_version": "1.0.0",
                "query_id": "q_test",
                "workspace_id": "ws_test",
                "privacy_mode": "local_private",
                "question_text": prompt,
            },
        )
        assert res.status_code == 200
        assert res.headers["X-Intelligence-Is-Mock"] == "true"
        body = res.json()
        _assert_matches_schema("answer_response.v1.schema.json", body)
        assert body["answer_outcome"] == expected_outcome
        assert body["abstained"] is expected_abstained


@pytest.mark.anyio
async def test_deterministic_adapter_covers_failure_and_error_scenarios() -> None:
    """Verify processing failure, invalid input, and provider unavailable scenarios."""
    adapter = DeterministicTestIntelligenceAdapter()

    failed_job = await adapter.ingest_document(
        DocumentIngestionRequest(
            workspace_id="ws_1",
            document_id="doc_fail_1",
            document_version=1,
            privacy_mode="local_private",
            filename="fail_sample.pdf",
            mime_type="application/pdf",
            sha256="a" * 64,
        )
    )
    _assert_matches_schema("processing_job.v1.schema.json", failed_job.model_dump(mode="json"))
    assert failed_job.status == "failed"

    with pytest.raises(ValidationPlatformError):
        await adapter.answer_question(
            QuestionRequest(
                query_id="q_bad",
                workspace_id="ws_1",
                privacy_mode="local_private",
                question_text="invalid input trigger",
            )
        )

    with pytest.raises(ProviderUnavailableError):
        await adapter.answer_question(
            QuestionRequest(
                query_id="q_unavail",
                workspace_id="ws_1",
                privacy_mode="local_private",
                question_text="unavailable provider trigger",
            )
        )


def test_privacy_routing_blocks_hosted_targets_for_local_private() -> None:
    """local_private workspaces must never route to non-localhost URLs."""
    settings = Settings(local_runtime_url="http://127.0.0.1:8000")
    local_cfg = WorkspacePrivacyConfig(
        workspace_id="ws_local",
        privacy_mode="local_private",
        sync_consent_granted=False,
        sync_consent_timestamp=None,
    )

    decision = resolve_runtime_target(local_cfg, settings)
    assert decision.is_local_only is True
    assert decision.target_base_url == "http://127.0.0.1:8000"

    app = create_app()
    client = TestClient(app)
    blocked = client.post(
        "/api/v1/privacy/validate-routing",
        json={
            "privacy_config": local_cfg.model_dump(mode="json"),
            "target_url": "https://api.example.com",
        },
    )
    assert blocked.status_code == 403
    err = blocked.json()
    _assert_matches_schema("error_response.v1.schema.json", err)
    assert err["error_code"] == "LOCAL_PRIVATE_HOSTED_ROUTING_BLOCKED"


def test_processing_job_transitions_and_error_response_model() -> None:
    """Verify state transition validator and ErrorResponse contract model."""
    validate_processing_job_transition("pending", "processing")
    validate_processing_job_transition("processing", "ready")
    with pytest.raises(ConflictPlatformError):
        validate_processing_job_transition("ready", "processing")

    err = ErrorResponse(error_code="SAFE_ERROR", message="Safe message")
    _assert_matches_schema("error_response.v1.schema.json", err.model_dump())
    assert validate_answer_response_invariants is not None
