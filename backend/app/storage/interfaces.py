"""Storage and job persistence boundary protocols (local SQLite/FS vs cloud Supabase)."""

from typing import Protocol

from backend.app.schemas.contracts import (
    DocumentMetadata,
    DocumentProcessingState,
    ProcessingJob,
    ProcessingStage,
)


class DocumentMetadataRepository(Protocol):
    """Abstract persistence boundary for DocumentMetadata records."""

    async def get_document(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> DocumentMetadata | None:
        """Retrieve a specific immutable document version within a workspace."""
        ...

    async def list_documents(self, workspace_id: str) -> list[DocumentMetadata]:
        """List documents belonging to an authorized workspace."""
        ...

    async def save_document(self, metadata: DocumentMetadata) -> DocumentMetadata:
        """Persist or update document metadata."""
        ...


class FileStorageBackend(Protocol):
    """Abstract binary PDF storage boundary (local filesystem vs private Supabase Storage)."""

    async def put_pdf(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
        content: bytes,
    ) -> str:
        """Store raw PDF bytes and return an opaque internal storage key."""
        ...

    async def get_pdf(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> bytes:
        """Retrieve raw PDF bytes for an authorized workspace document."""
        ...

    async def delete_pdf(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> None:
        """Delete stored PDF bytes for a document version."""
        ...


class ProcessingJobStore(Protocol):
    """Abstract state store for asynchronous ingestion ProcessingJob records."""

    async def create_job(self, job: ProcessingJob) -> ProcessingJob:
        """Persist a newly queued ProcessingJob."""
        ...

    async def get_job(self, workspace_id: str, job_id: str) -> ProcessingJob | None:
        """Fetch a ProcessingJob scoped to a workspace."""
        ...

    async def update_job_state(
        self,
        workspace_id: str,
        job_id: str,
        status: DocumentProcessingState,
        stage: ProcessingStage,
    ) -> ProcessingJob:
        """Update job state after validating allowed transitions."""
        ...
