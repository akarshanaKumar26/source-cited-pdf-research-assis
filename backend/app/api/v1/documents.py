"""Version 1 document upload and processing job endpoints (Phase 2-B)."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_document_service,
    require_local_session,
)
from backend.app.core.errors import PlatformError
from backend.app.schemas.contracts import DocumentMetadata, ProcessingJob
from backend.app.schemas.document import (
    DocumentListResponse,
    DocumentUploadResponse,
    ProcessingJobTransitionRequest,
)
from backend.app.services.document_service import SQLiteDocumentService

logger = logging.getLogger(__name__)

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
    request: Request,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
    file: Annotated[UploadFile, File(...)],
) -> DocumentUploadResponse:
    """Validate and store a PDF upload, enqueue a ProcessingJob, and dispatch it."""
    response = await service.upload_pdf(workspace_id, file)
    runner = getattr(request.app.state, "job_runner", None)
    if runner is None:
        logger.warning(
            "PDF upload %s committed as pending; background job runner is unavailable.",
            response.job.job_id,
        )
        return response
    try:
        runner.submit_job(workspace_id, response.job.job_id)
    except PlatformError as exc:
        logger.warning(
            "PDF upload %s committed as pending; background dispatch deferred (%s).",
            response.job.job_id,
            exc.error_code,
        )
    except Exception:
        logger.exception(
            "PDF upload %s committed as pending; background dispatch failed unexpectedly.",
            response.job.job_id,
        )
    return response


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


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document with no active processing jobs",
)
async def delete_document(
    workspace_id: str,
    document_id: str,
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> Response:
    """Delete a workspace document, cascading jobs/pages/chunks, then remove the stored PDF."""
    service.delete_document(workspace_id, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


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
    settings: Annotated[Settings, Depends(get_app_settings)],
    service: Annotated[SQLiteDocumentService, Depends(get_document_service)],
) -> ProcessingJob:
    """Advance a ProcessingJob through valid lifecycle states (test environments only)."""
    if settings.app_env.lower() not in {"test", "testing"}:
        raise PlatformError(
            error_code="JOB_TRANSITION_FORBIDDEN",
            message="Manual job state transitions are restricted to internal processing and test environments.",
            status_code=403,
        )
    return service.transition_job(workspace_id, job_id, payload)
