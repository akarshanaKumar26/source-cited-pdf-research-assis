"""Test-only cross-module integration bridge between platform and intelligence.

IMPORTANT:
- Strictly for development and automated cross-module integration testing.
- Must NEVER be enabled in production or represented as real AI inference.
- Consumes Member 1's published ``intelligence.testing`` and
  ``intelligence.pipeline`` components directly.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.errors import (
    PlatformError,
    ProviderUnavailableError,
    ValidationPlatformError,
)
from backend.app.schemas.contracts import AnswerResponse as PlatformAnswerResponse
from backend.app.schemas.contracts import ProcessingJob
from backend.app.schemas.contracts import QuestionRequest as PlatformQuestionRequest
from backend.app.schemas.validators import (
    validate_answer_response_invariants,
    validate_processing_job_transition,
)
from backend.app.services.intelligence_boundary import DocumentIngestionRequest
from intelligence.config.settings import ChunkingConfig
from intelligence.pipeline.contracts import PageExtraction as IntelPageExtraction
from intelligence.pipeline.contracts import QuestionRequest as IntelQuestionRequest
from intelligence.pipeline.contracts import TextChunk as IntelTextChunk
from intelligence.pipeline.contracts import validate_verified_answer
from intelligence.pipeline.errors import ContractValidationError as IntelContractValidationError
from intelligence.pipeline.errors import ExtractionError as IntelExtractionError
from intelligence.pipeline.errors import IntelligenceError
from intelligence.pipeline.errors import (
    InvalidEvidenceReferenceError as IntelInvalidEvidenceReferenceError,
)
from intelligence.pipeline.errors import (
    NotImplementedCapabilityError as IntelNotImplementedCapabilityError,
)
from intelligence.pipeline.errors import ProviderUnavailableError as IntelProviderUnavailableError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.testing import (
    DeterministicTestPDFExtractor,
    DeterministicTestQAPipeline,
    build_synthetic_ingestion_bundle,
)
from intelligence.testing.adapters import SyntheticScenario


class _IdentitySyntheticNormalizer:
    """Test-only pass-through normalizer for extraction-only integration tests."""

    def normalize_page(self, page: IntelPageExtraction) -> IntelPageExtraction:
        return page


class _SyntheticPageChunker:
    """Test-only chunker delegating to Member 1's synthetic ingestion bundle."""

    def chunk_pages(
        self,
        pages: list[IntelPageExtraction],
        config: ChunkingConfig,
    ) -> list[IntelTextChunk]:
        if not pages:
            return []
        _, chunks, _ = build_synthetic_ingestion_bundle(
            document_id=pages[0].document_id,
            document_version=pages[0].document_version,
        )
        return chunks


def map_intelligence_error_to_platform(exc: IntelligenceError) -> PlatformError:
    """Translate intelligence exceptions into safe ErrorResponse-backed PlatformError."""
    if isinstance(exc, IntelNotImplementedCapabilityError):
        return ProviderUnavailableError(
            "Requested intelligence capability is not implemented.",
            error_code="CAPABILITY_NOT_IMPLEMENTED",
            retryable=False,
        )
    if isinstance(exc, IntelProviderUnavailableError):
        return ProviderUnavailableError(
            "Intelligence provider is unavailable.",
            error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE",
            retryable=exc.retryable,
        )
    if isinstance(exc, IntelInvalidEvidenceReferenceError):
        return ValidationPlatformError(
            "Evidence reference validation failed or referenced unauthorized evidence.",
            error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
            status_code=403,
        )
    if isinstance(exc, IntelExtractionError):
        return ValidationPlatformError(
            "PDF extraction failed.",
            error_code="PDF_EXTRACTION_FAILED",
            status_code=422,
        )
    if isinstance(exc, IntelContractValidationError):
        return ValidationPlatformError(
            "Contract invariant validation failed.",
            error_code="CONTRACT_VALIDATION_FAILED",
            status_code=422,
        )
    return ValidationPlatformError(
        "Intelligence validation error.",
        error_code="INTELLIGENCE_VALIDATION_ERROR",
        status_code=422,
    )


def _select_scenario(question_text: str) -> SyntheticScenario:
    normalized = question_text.strip().lower()
    if "unavailable" in normalized:
        return "provider_failure"
    if "invalid_evidence" in normalized:
        return "invalid_evidence_reference"
    if "contradict" in normalized:
        return "contradicted_claim"
    if "insufficient" in normalized:
        return "insufficient_evidence"
    if "abstain" in normalized:
        return "full_abstention"
    if "partial" in normalized:
        return "partial_answer"
    return "supported_claim"


class CrossModuleDeterministicBridge:
    """Test-only IntelligenceAdapter bridging platform contracts to intelligence.testing."""

    provider_name: str = "cross_module_deterministic_test_bridge"
    is_mock: bool = True

    def __init__(self, *, app_env: str = "development") -> None:
        if app_env.lower() == "production":
            raise ProviderUnavailableError(
                "Cross-module deterministic test bridge is forbidden in production.",
                retryable=False,
            )

    async def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "is_mock": self.is_mock,
            "available": True,
            "status": "test_bridge_only",
        }

    def extract_and_chunk(
        self,
        pdf_path: Path,
        request: DocumentIngestionRequest,
    ) -> tuple[list[IntelPageExtraction], list[IntelTextChunk], ProcessingJob]:
        """Run Phase 2 extraction-only orchestrator without embeddings; platform owns ProcessingJob."""
        now = datetime.now(UTC)
        job = ProcessingJob(
            job_id=f"job_{request.document_id}_v{request.document_version}",
            document_id=request.document_id,
            document_version=request.document_version,
            workspace_id=request.workspace_id,
            status="pending",
            stage="queued",
            created_at=now,
        )
        validate_processing_job_transition(job.status, "processing")
        job.status = "processing"
        job.stage = "extracting"
        job.started_at = now

        orchestrator = IntelligenceOrchestrator(
            extractor=DeterministicTestPDFExtractor(),
            normalizer=_IdentitySyntheticNormalizer(),
            chunker=_SyntheticPageChunker(),
        )
        try:
            pages, chunks = orchestrator.extract_and_chunk_document(
                pdf_path=pdf_path,
                document_id=request.document_id,
                document_version=request.document_version,
            )
        except IntelligenceError as exc:
            validate_processing_job_transition(job.status, "failed")
            platform_err = map_intelligence_error_to_platform(exc)
            job.status = "failed"
            job.stage = "failed"
            job.error = platform_err.to_error_response()
            job.completed_at = datetime.now(UTC)
            raise platform_err from exc

        validate_processing_job_transition(job.status, "ready")
        job.status = "ready"
        job.stage = "completed"
        job.completed_at = datetime.now(UTC)
        return pages, chunks, job

    async def ingest_document(self, request: DocumentIngestionRequest) -> ProcessingJob:
        if "invalid" in request.filename.lower():
            raise ValidationPlatformError(
                "Synthetic test fixture: invalid document input.",
                error_code="INVALID_DOCUMENT_INPUT",
            )
        _, _, job = self.extract_and_chunk(Path(request.filename), request)
        return job

    async def get_processing_status(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> ProcessingJob:
        now = datetime.now(UTC)
        return ProcessingJob(
            job_id=f"job_{document_id}_v{document_version}",
            document_id=document_id,
            document_version=document_version,
            workspace_id=workspace_id,
            status="ready",
            stage="completed",
            created_at=now,
            started_at=now,
            completed_at=now,
        )

    async def answer_question(
        self,
        request: PlatformQuestionRequest,
        *,
        authorized_document_ids: set[str] | None = None,
        expected_document_versions: dict[str, int] | None = None,
    ) -> PlatformAnswerResponse:
        normalized = request.question_text.strip().lower()
        if not normalized or "invalid_request" in normalized:
            raise ValidationPlatformError(
                "Synthetic test fixture: invalid question input.",
                error_code="INVALID_QUESTION_INPUT",
            )

        intel_req = IntelQuestionRequest.model_validate(request.to_contract_dict())
        scenario = _select_scenario(request.question_text)
        pipeline = DeterministicTestQAPipeline(scenario=scenario)

        try:
            intel_answer = pipeline.answer_question(intel_req)
            authorized_evidence_ids = {c.evidence.evidence_id for c in intel_answer.citations}
            trusted_by_id = {c.evidence.evidence_id: c.evidence for c in intel_answer.citations}
            validate_verified_answer(
                intel_answer,
                authorized_evidence_ids=authorized_evidence_ids,
                trusted_evidence_by_id=trusted_by_id,
                authorized_document_ids=authorized_document_ids,
                expected_document_versions=expected_document_versions,
            )
        except IntelligenceError as exc:
            raise map_intelligence_error_to_platform(exc) from exc

        platform_answer = PlatformAnswerResponse.model_validate(intel_answer.to_contract_dict())
        return validate_answer_response_invariants(
            platform_answer,
            authorized_evidence_ids=authorized_evidence_ids,
        )
