"""Deterministic test-only intelligence adapter for independent platform development.

IMPORTANT:
- This adapter is strictly for development and automated testing.
- It must NEVER be enabled in production or represented as real AI inference.
"""

from typing import Any

from backend.app.core.errors import ProviderUnavailableError, ValidationPlatformError
from backend.app.schemas.contracts import AnswerResponse, ProcessingJob, QuestionRequest
from backend.app.schemas.validators import validate_answer_response_invariants
from backend.app.services.fixtures.synthetic_contracts import (
    build_abstained_answer,
    build_failed_processing_job,
    build_partial_answer,
    build_ready_processing_job,
    build_successful_answer,
)
from backend.app.services.intelligence_boundary import DocumentIngestionRequest


class DeterministicTestIntelligenceAdapter:
    """Test-only adapter returning deterministic contract-conforming synthetic fixtures."""

    provider_name: str = "deterministic_test_adapter"
    is_mock: bool = True

    async def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "is_mock": self.is_mock,
            "available": True,
            "status": "test_adapter_only",
        }

    async def ingest_document(self, request: DocumentIngestionRequest) -> ProcessingJob:
        if "invalid" in request.filename.lower():
            raise ValidationPlatformError(
                "Synthetic test fixture: invalid document input.",
                error_code="INVALID_DOCUMENT_INPUT",
            )
        if "unavailable" in request.filename.lower():
            raise ProviderUnavailableError(
                "Synthetic test fixture: intelligence provider unavailable.",
                error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE",
            )
        if "fail" in request.filename.lower() or "fail" in request.document_id.lower():
            return build_failed_processing_job(
                request.workspace_id,
                request.document_id,
                request.document_version,
            )
        return build_ready_processing_job(
            request.workspace_id,
            request.document_id,
            request.document_version,
        )

    async def get_processing_status(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> ProcessingJob:
        if "fail" in document_id.lower():
            return build_failed_processing_job(workspace_id, document_id, document_version)
        return build_ready_processing_job(workspace_id, document_id, document_version)

    async def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        normalized = request.question_text.strip().lower()
        if not normalized or "invalid" in normalized:
            raise ValidationPlatformError(
                "Synthetic test fixture: invalid question input.",
                error_code="INVALID_QUESTION_INPUT",
            )
        if "unavailable" in normalized:
            raise ProviderUnavailableError(
                "Synthetic test fixture: intelligence provider unavailable.",
                error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE",
            )

        if "abstain" in normalized:
            answer, authorized_ids = build_abstained_answer(request)
        elif "partial" in normalized:
            answer, authorized_ids = build_partial_answer(request)
        else:
            answer, authorized_ids = build_successful_answer(request)

        return validate_answer_response_invariants(answer, authorized_evidence_ids=authorized_ids)
