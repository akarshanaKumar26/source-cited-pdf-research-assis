"""Application-side intelligence adapter boundary using shared v1.0.0 contracts.

Platform code depends only on this Protocol and shared contracts, never on
internal intelligence package implementation details.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from backend.app.core.errors import ProviderUnavailableError
from backend.app.schemas.contracts import (
    AnswerResponse,
    ProcessingJob,
    QuestionRequest,
    WorkspacePrivacyMode,
)


@dataclass(frozen=True, slots=True)
class DocumentIngestionRequest:
    """Platform-to-intelligence ingestion handoff payload."""

    workspace_id: str
    document_id: str
    document_version: int
    privacy_mode: WorkspacePrivacyMode
    filename: str
    mime_type: str
    sha256: str


class IntelligenceAdapter(Protocol):
    """Application-side boundary for intelligence pipeline operations."""

    provider_name: str
    is_mock: bool

    async def health_check(self) -> dict[str, Any]:
        """Report honest provider availability and mode."""
        ...

    async def ingest_document(self, request: DocumentIngestionRequest) -> ProcessingJob:
        """Start or execute document ingestion and return a ProcessingJob."""
        ...

    async def get_processing_status(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> ProcessingJob:
        """Return current processing status for an immutable document version."""
        ...

    async def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        """Execute evidence-verified QA and return a contract-conforming AnswerResponse."""
        ...


class UnconfiguredIntelligenceAdapter:
    """Default production-safe adapter when no intelligence provider is wired."""

    provider_name: str = "unconfigured"
    is_mock: bool = False

    async def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "is_mock": self.is_mock,
            "available": False,
            "status": "not_implemented",
        }

    async def ingest_document(self, request: DocumentIngestionRequest) -> ProcessingJob:
        raise ProviderUnavailableError(
            "No intelligence provider is configured for document ingestion.",
            retryable=False,
        )

    async def get_processing_status(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> ProcessingJob:
        raise ProviderUnavailableError(
            "No intelligence provider is configured for processing status.",
            retryable=False,
        )

    async def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        raise ProviderUnavailableError(
            "No intelligence provider is configured for question answering.",
            retryable=False,
        )
