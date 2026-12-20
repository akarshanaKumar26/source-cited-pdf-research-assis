"""Typed Pydantic schemas for document upload and processing job lifecycle (Phase 2-B)."""

from pydantic import Field

from backend.app.schemas.contracts import (
    ContractModel,
    DocumentMetadata,
    DocumentProcessingState,
    ErrorResponse,
    ProcessingJob,
    ProcessingStage,
)


class DocumentUploadResponse(ContractModel):
    """Response returned after validating and persisting a PDF upload."""

    document: DocumentMetadata
    job: ProcessingJob


class DocumentListResponse(ContractModel):
    """List of documents belonging to a workspace."""

    documents: list[DocumentMetadata]
    total: int = Field(ge=0)


class ProcessingJobTransitionRequest(ContractModel):
    """Request payload for advancing a ProcessingJob state."""

    status: DocumentProcessingState
    stage: ProcessingStage
    error: ErrorResponse | None = None
