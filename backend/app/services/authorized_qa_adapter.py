"""Platform-owned trusted authorization and QA adapter (Stage 2E-1).

Provides an injectable boundary around verified QA execution without importing
heavyweight ML/vector dependencies or requiring unmerged intelligence implementations.
"""

from __future__ import annotations

from typing import Any, Protocol

from backend.app.core.errors import (
    PlatformError,
    ProviderUnavailableError,
    ValidationPlatformError,
)
from backend.app.schemas.contracts import (
    AnswerResponse,
    LatencyMs,
    ModelMetadata,
    ProcessingJob,
    QuestionRequest,
)
from backend.app.schemas.validators import validate_answer_response_invariants
from backend.app.services.index_manager import (
    AuthorizedRetrievalScope,
    WorkspaceIndexManager,
    WorkspaceIndexSnapshot,
)
from backend.app.services.intelligence_boundary import DocumentIngestionRequest
from intelligence.pipeline.errors import (
    ContractValidationError as IntelligenceContractValidationError,
)
from intelligence.pipeline.errors import (
    InvalidEvidenceReferenceError as IntelligenceInvalidEvidenceError,
)
from intelligence.pipeline.errors import (
    ProviderUnavailableError as IntelligenceProviderUnavailableError,
)


class AuthorizedQARunner(Protocol):
    """Injectable protocol for verified QA execution over a trusted scope and snapshot."""

    provider_name: str
    is_mock: bool

    def is_available(self) -> bool:
        """Return True iff the QA provider is ready to serve local requests."""
        ...

    def answer_question_authorized(
        self,
        request: QuestionRequest,
        *,
        authorization_scope: AuthorizedRetrievalScope,
        snapshot: WorkspaceIndexSnapshot,
    ) -> AnswerResponse:
        """Execute verified QA strictly within ``authorization_scope`` and ``snapshot``."""
        ...


class AuthorizedQAIntelligenceAdapter:
    """IntelligenceAdapter enforcing SQLite-authoritative scope, snapshot, and citation checks."""

    def __init__(
        self,
        index_manager: WorkspaceIndexManager,
        qa_runner: AuthorizedQARunner | None = None,
    ) -> None:
        self._index_manager = index_manager
        self._qa_runner = qa_runner

    @property
    def provider_name(self) -> str:
        if self._qa_runner is None:
            return "intelligence_package"
        return self._qa_runner.provider_name

    @property
    def is_mock(self) -> bool:
        if self._qa_runner is None:
            return False
        return bool(self._qa_runner.is_mock)

    async def health_check(self) -> dict[str, Any]:
        runner_ready = self._qa_runner is not None and bool(self._qa_runner.is_available())
        index_ready = self._index_manager.is_available()
        available = runner_ready and index_ready
        return {
            "provider": self.provider_name,
            "is_mock": self.is_mock,
            "available": available,
            "status": "operational" if available else "unavailable",
        }

    async def ingest_document(self, request: DocumentIngestionRequest) -> ProcessingJob:
        raise ProviderUnavailableError(
            "Direct adapter ingestion is handled by LocalBackgroundJobRunner.",
            retryable=False,
        )

    async def get_processing_status(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> ProcessingJob:
        raise ProviderUnavailableError(
            "Processing status is served by the platform job API.",
            retryable=False,
        )

    def _build_empty_scope_abstention(
        self,
        request: QuestionRequest,
        workspace_id: str,
    ) -> AnswerResponse:
        return AnswerResponse(
            contract_version="1.0.0",
            query_id=request.query_id,
            workspace_id=workspace_id,
            privacy_mode="local_private",
            answer_outcome="abstained",
            abstained=True,
            abstention_reason="no_relevant_evidence",
            abstention_detail="No authorized indexed documents are available in this workspace.",
            answer_text="",
            raw_claims_count=0,
            retained_claims=[],
            verifications=[],
            citations=[],
            model_metadata=ModelMetadata(
                generator_model_id=self.provider_name,
                verifier_model_id="none",
                embedding_model_id="none",
                prompt_version="none",
            ),
            latency_ms=LatencyMs(
                retrieval_ms=0.0,
                generation_ms=0.0,
                verification_ms=0.0,
                total_ms=0.0,
            ),
        )

    def _validate_authorized_citations(
        self,
        answer: AnswerResponse,
        scope: AuthorizedRetrievalScope,
    ) -> None:
        if answer.workspace_id != scope.workspace_id:
            raise PlatformError(
                error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
                message="Answer workspace does not match the authorized workspace.",
                status_code=403,
            )

        authorized_ev_ids: set[str] = set()
        for citation in answer.citations:
            ev = citation.evidence
            expected_ver = scope.expected_document_versions.get(ev.document_id)
            if ev.document_id not in scope.authorized_document_ids or expected_ver is None:
                raise PlatformError(
                    error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
                    message="Citation references a document outside the authorized scope.",
                    status_code=403,
                )
            if ev.document_version != expected_ver:
                raise PlatformError(
                    error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
                    message="Citation document version does not match the authorized version.",
                    status_code=403,
                )
            authorized_ev_ids.add(ev.evidence_id)

        validate_answer_response_invariants(answer, authorized_ev_ids)

    async def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        if self._qa_runner is None or not self._qa_runner.is_available():
            raise ProviderUnavailableError(
                "No QA runner is currently available.",
                error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE",
                retryable=True,
            )

        # Build SQLite-authoritative scope first (validates workspace existence & local_private).
        has_ready = self._index_manager.has_ready_documents(request.workspace_id)
        if not has_ready:
            return self._build_empty_scope_abstention(request, request.workspace_id)

        scope = self._index_manager.build_authorization_scope(
            request.workspace_id,
            requested_document_ids=request.document_ids,
        )
        snapshot = self._index_manager.get_snapshot(scope.workspace_id)
        if snapshot is None:
            raise ProviderUnavailableError(
                "Workspace retrieval index snapshot is not available.",
                error_code="INDEX_UNAVAILABLE",
                retryable=True,
            )

        if not scope.authorized_document_ids:
            return self._build_empty_scope_abstention(request, scope.workspace_id)

        try:
            answer = self._qa_runner.answer_question_authorized(
                request,
                authorization_scope=scope,
                snapshot=snapshot,
            )
        except PlatformError:
            raise
        except IntelligenceInvalidEvidenceError as exc:
            raise PlatformError(
                error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
                message="Evidence reference failed authorization validation.",
                status_code=403,
            ) from exc
        except IntelligenceContractValidationError as exc:
            raise ValidationPlatformError(
                "Intelligence response failed contract validation.",
                error_code="CONTRACT_VALIDATION_FAILED",
                status_code=422,
            ) from exc
        except IntelligenceProviderUnavailableError as exc:
            raise ProviderUnavailableError(
                "Intelligence provider is temporarily unavailable.",
                error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE",
                retryable=True,
            ) from exc
        except Exception as exc:
            raise PlatformError(
                error_code="QA_EXECUTION_FAILED",
                message="An unexpected internal error occurred during question answering.",
                status_code=500,
            ) from exc

        if not isinstance(answer, AnswerResponse):
            raise ValidationPlatformError(
                "QA runner returned an invalid response object.",
                error_code="CONTRACT_VALIDATION_FAILED",
                status_code=422,
            )

        self._validate_authorized_citations(answer, scope)
        return answer
