"""Version 1 document upload and processing job endpoints (Phase 2-B)."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.core.dependencies import get_document_service, require_local_session
from backend.app.schemas.contracts import DocumentMetadata, ProcessingJob
from backend.app.schemas.document import (
    DocumentListResponse,
    DocumentUploadResponse,
    ProcessingJobTransitionRequest,
)
from backend.app.services.document_service import SQLiteDocumentService

router = APIRouter(
    prefix="/workspaces/{workspace_id}",
    tags=["documents"],
    dependencies=[Depends(require_local_session)],
)


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    response_model_exclude_none=True,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF document into an isolated workspace",
)
async def upload_document(
    workspace_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
    file: Annotated[UploadFile, File(...)],
) -> DocumentUploadResponse:
    """Validate and store a PDF upload and enqueue a ProcessingJob."""
    return await service.upload_pdf(workspace_id, file)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    response_model_exclude_none=True,
    summary="List documents in a workspace",
)
async def list_documents(
    workspace_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> DocumentListResponse:
    """List documents belonging to an authorized workspace."""
    docs = service.list_documents(workspace_id)
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get(
    "/documents/{document_id}",
    response_model=DocumentMetadata,
    response_model_exclude_none=True,
    summary="Get document metadata within a workspace",
)
async def get_document(
    workspace_id: str,
    document_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> DocumentMetadata:
    """Retrieve metadata for a document scoped to the given workspace."""
    return service.get_document(workspace_id, document_id)


@router.get(
    "/documents/{document_id}/content",
    summary="Stream PDF content for an existing workspace document",
)
async def get_document_content(
    workspace_id: str,
    document_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> FileResponse:
    """Serve the stored PDF inline without caching or exposing internal paths."""
    pdf_path, original_filename = service.get_document_file(workspace_id, document_id)
    safe_name = original_filename.replace('"', "").replace("\r", "").replace("\n", "")
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "Cache-Control": "no-store, no-cache, must-revalidate, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/jobs/{job_id}",
    response_model=ProcessingJob,
    response_model_exclude_none=True,
    summary="Get processing job status within a workspace",
)
async def get_processing_job(
    workspace_id: str,
    job_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> ProcessingJob:
    """Retrieve a ProcessingJob scoped to the given workspace."""
    return service.get_job(workspace_id, job_id)


@router.patch(
    "/jobs/{job_id}",
    response_model=ProcessingJob,
    response_model_exclude_none=True,
    summary="Transition processing job status",
)
async def transition_processing_job(
    workspace_id: str,
    job_id: str,
    payload: ProcessingJobTransitionRequest,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> ProcessingJob:
    """Advance a ProcessingJob through valid lifecycle states."""
    return service.transition_job(workspace_id, job_id, payload)
