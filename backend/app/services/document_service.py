"""Document metadata and ProcessingJob lifecycle service (Phase 2-B)."""

import logging
import secrets
from datetime import UTC, datetime
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    PrivacyBoundaryError,
    ValidationPlatformError,
)
from backend.app.database.session import get_sqlite_session_factory, validate_workspace_id
from backend.app.models.document import DocumentRecord, ProcessingJobRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.schemas.contracts import (
    DocumentMetadata,
    DocumentProcessingState,
    ErrorResponse,
    ProcessingJob,
    ProcessingStage,
    WorkspacePrivacyMode,
)
from backend.app.schemas.document import (
    DocumentUploadResponse,
    ProcessingJobTransitionRequest,
)
from backend.app.schemas.validators import validate_processing_job_transition
from backend.app.services.index_manager import WorkspaceIndexManager
from backend.app.storage.local_pdf_storage import (
    delete_stored_pdf,
    resolve_stored_pdf_path,
    sanitize_original_filename,
    save_pdf_stream,
)

ALLOWED_UPLOAD_MIME_TYPES = frozenset({"application/pdf", "application/octet-stream"})
ACTIVE_JOB_STATUSES = ("pending", "processing")

logger = logging.getLogger(__name__)

STATUS_ALLOWED_STAGES: dict[DocumentProcessingState, frozenset[ProcessingStage]] = {
    "pending": frozenset({"queued"}),
    "processing": frozenset({"extracting", "normalizing", "chunking", "embedding", "indexing"}),
    "ready": frozenset({"completed"}),
    "failed": frozenset({"failed"}),
}


def _to_document_metadata(record: DocumentRecord) -> DocumentMetadata:
    state: DocumentProcessingState = record.processing_state  # type: ignore[assignment]
    return DocumentMetadata(
        contract_version="1.0.0",
        document_id=record.document_id,
        document_version=record.document_version,
        workspace_id=record.workspace_id,
        owner_id=None,
        privacy_mode="local_private",
        filename=record.original_filename,
        mime_type=record.mime_type,
        sha256=record.sha256,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        processing_state=state,
        error_message=record.error_message,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _to_processing_job(record: ProcessingJobRecord) -> ProcessingJob:
    status_val: DocumentProcessingState = record.status  # type: ignore[assignment]
    stage_val: ProcessingStage = record.stage  # type: ignore[assignment]
    err: ErrorResponse | None = None
    if record.error_code and record.error_message:
        err = ErrorResponse(
            error_code=record.error_code,
            message=record.error_message,
            retryable=False,
        )
    return ProcessingJob(
        contract_version="1.0.0",
        job_id=record.job_id,
        document_id=record.document_id,
        document_version=record.document_version,
        workspace_id=record.workspace_id,
        status=status_val,
        stage=stage_val,
        error=err,
        created_at=record.created_at,
        started_at=record.started_at,
        completed_at=record.completed_at,
    )


class SQLiteDocumentService:
    """SQLite-backed document metadata and job lifecycle service."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        storage_root: str,
        max_upload_size_bytes: int,
        index_manager: WorkspaceIndexManager | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._storage_root = storage_root
        self._max_upload_size_bytes = max_upload_size_bytes
        self._index_manager = index_manager

    def _require_local_workspace(self, session: Session, workspace_id: str) -> WorkspaceRecord:
        safe_ws_id = validate_workspace_id(workspace_id)
        ws = session.get(WorkspaceRecord, safe_ws_id)
        if ws is None:
            raise NotFoundPlatformError(
                "Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        privacy: WorkspacePrivacyMode = (
            "cloud_synced" if ws.privacy_mode == "cloud_synced" else "local_private"
        )
        if privacy != "local_private":
            raise PrivacyBoundaryError(
                "Only local_private workspaces are enabled in Phase 2-B.",
                error_code="CLOUD_SYNC_NOT_ENABLED",
            )
        return ws

    async def upload_pdf(
        self,
        workspace_id: str,
        upload_file: UploadFile,
    ) -> DocumentUploadResponse:
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            self._require_local_workspace(session, safe_ws_id)

        original_filename = sanitize_original_filename(upload_file.filename)
        content_type = (upload_file.content_type or "application/pdf").lower().split(";")[0].strip()
        if content_type not in ALLOWED_UPLOAD_MIME_TYPES:
            raise ValidationPlatformError(
                "Unsupported MIME type; only application/pdf is accepted.",
                error_code="INVALID_MIME_TYPE",
                status_code=422,
            )

        document_id = f"doc_{secrets.token_hex(12)}"
        job_id = f"job_{secrets.token_hex(12)}"
        document_version = 1

        stored = await save_pdf_stream(
            storage_root=self._storage_root,
            workspace_id=safe_ws_id,
            document_id=document_id,
            document_version=document_version,
            upload_file=upload_file,
            max_size_bytes=self._max_upload_size_bytes,
        )

        now = datetime.now(UTC)
        doc_record = DocumentRecord(
            document_id=document_id,
            document_version=document_version,
            workspace_id=safe_ws_id,
            original_filename=original_filename,
            stored_filename=stored.stored_filename,
            mime_type="application/pdf",
            sha256=stored.sha256,
            file_size_bytes=stored.file_size_bytes,
            page_count=0,
            processing_state="pending",
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        job_record = ProcessingJobRecord(
            job_id=job_id,
            document_id=document_id,
            document_version=document_version,
            workspace_id=safe_ws_id,
            status="pending",
            stage="queued",
            created_at=now,
        )

        try:
            with self._session_factory() as session:
                session.add(doc_record)
                session.add(job_record)
                session.commit()
                session.refresh(doc_record)
                session.refresh(job_record)
                return DocumentUploadResponse(
                    document=_to_document_metadata(doc_record),
                    job=_to_processing_job(job_record),
                )
        except Exception as exc:
            delete_stored_pdf(self._storage_root, safe_ws_id, stored.stored_filename)
            raise PlatformError(
                error_code="DOCUMENT_PERSISTENCE_FAILED",
                message="Unable to persist uploaded document metadata.",
                status_code=500,
            ) from exc

    def list_documents(self, workspace_id: str) -> list[DocumentMetadata]:
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            rows = session.scalars(
                select(DocumentRecord)
                .where(DocumentRecord.workspace_id == ws.workspace_id)
                .order_by(DocumentRecord.created_at.desc())
            ).all()
            return [_to_document_metadata(row) for row in rows]

    def get_document(self, workspace_id: str, document_id: str) -> DocumentMetadata:
        if not document_id or "/" in document_id or "\\" in document_id or ".." in document_id:
            raise ValidationPlatformError(
                "Invalid document identifier.",
                error_code="INVALID_DOCUMENT_ID",
                status_code=422,
            )
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            record = session.get(DocumentRecord, document_id)
            if record is None or record.workspace_id != ws.workspace_id:
                raise NotFoundPlatformError(
                    "Document not found in workspace.",
                    error_code="DOCUMENT_NOT_FOUND",
                )
            return _to_document_metadata(record)

    def get_document_file(self, workspace_id: str, document_id: str) -> tuple[Path, str]:
        if not document_id or "/" in document_id or "\\" in document_id or ".." in document_id:
            raise ValidationPlatformError(
                "Invalid document identifier.",
                error_code="INVALID_DOCUMENT_ID",
                status_code=422,
            )
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            record = session.get(DocumentRecord, document_id)
            if record is None or record.workspace_id != ws.workspace_id:
                raise NotFoundPlatformError(
                    "Document not found in workspace.",
                    error_code="DOCUMENT_NOT_FOUND",
                )
            pdf_path = resolve_stored_pdf_path(
                self._storage_root,
                ws.workspace_id,
                record.stored_filename,
            )
            return pdf_path, record.original_filename

    def delete_document(self, workspace_id: str, document_id: str) -> None:
        """Delete a document when no active jobs exist, cascading DB rows then removing PDF."""
        if (
            not document_id
            or "/" in document_id
            or "\\" in document_id
            or ".." in document_id
            or "\x00" in document_id
        ):
            raise ValidationPlatformError(
                "Invalid document identifier.",
                error_code="INVALID_DOCUMENT_ID",
                status_code=422,
            )

        with self._session_factory() as session:
            try:
                # Acquire a SQLite write lock so the active-job check and delete serialize
                # safely against concurrent deletion and worker claim_job() updates.
                session.execute(text("BEGIN IMMEDIATE"))
                ws = self._require_local_workspace(session, workspace_id)
                doc = session.get(DocumentRecord, document_id)
                if doc is None or doc.workspace_id != ws.workspace_id:
                    raise NotFoundPlatformError(
                        "Document not found in workspace.",
                        error_code="DOCUMENT_NOT_FOUND",
                    )
                active_job_id = session.scalar(
                    select(ProcessingJobRecord.job_id)
                    .where(
                        ProcessingJobRecord.workspace_id == ws.workspace_id,
                        ProcessingJobRecord.document_id == doc.document_id,
                        ProcessingJobRecord.status.in_(ACTIVE_JOB_STATUSES),
                    )
                    .limit(1)
                )
                if active_job_id is not None:
                    raise ConflictPlatformError(
                        "Document cannot be deleted while processing is pending or active.",
                        error_code="DOCUMENT_PROCESSING_ACTIVE",
                    )
                stored_filename = doc.stored_filename
                safe_ws_id = ws.workspace_id
                session.delete(doc)
                session.commit()
            except PlatformError:
                session.rollback()
                raise
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="DOCUMENT_DELETE_FAILED",
                    message="Unable to delete document metadata.",
                    status_code=500,
                ) from exc

        if self._index_manager is not None:
            try:
                self._index_manager.invalidate_document(safe_ws_id, document_id)
            except Exception as exc:  # noqa: BLE001 - post-commit invalidation must not mask committed delete
                logger.warning(
                    "Document %s deleted from database, but index invalidation failed (%s).",
                    document_id,
                    type(exc).__name__,
                )

        try:
            delete_stored_pdf(self._storage_root, safe_ws_id, stored_filename)
        except PlatformError as exc:
            logger.warning(
                "Document %s deleted from database, but PDF cleanup was rejected (%s).",
                document_id,
                exc.error_code,
            )
        except OSError:
            logger.warning(
                "Document %s deleted from database, but PDF file removal failed.",
                document_id,
            )

    def get_job(self, workspace_id: str, job_id: str) -> ProcessingJob:
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            record = session.get(ProcessingJobRecord, job_id)
            if record is None or record.workspace_id != ws.workspace_id:
                raise NotFoundPlatformError(
                    "Processing job not found in workspace.",
                    error_code="JOB_NOT_FOUND",
                )
            return _to_processing_job(record)

    def transition_job(
        self,
        workspace_id: str,
        job_id: str,
        payload: ProcessingJobTransitionRequest,
    ) -> ProcessingJob:
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            job = session.get(ProcessingJobRecord, job_id)
            if job is None or job.workspace_id != ws.workspace_id:
                raise NotFoundPlatformError(
                    "Processing job not found in workspace.",
                    error_code="JOB_NOT_FOUND",
                )
            current_status: DocumentProcessingState = job.status  # type: ignore[assignment]
            validate_processing_job_transition(current_status, payload.status)

            if payload.stage not in STATUS_ALLOWED_STAGES[payload.status]:
                raise ValidationPlatformError(
                    f"Stage '{payload.stage}' is not valid for job status '{payload.status}'.",
                    error_code="INVALID_JOB_STAGE",
                    status_code=422,
                )
            if payload.status == "failed" and payload.error is None:
                raise ValidationPlatformError(
                    "Error details are required when transitioning a job to 'failed'.",
                    error_code="MISSING_JOB_ERROR_DETAIL",
                    status_code=422,
                )
            if payload.status != "failed" and payload.error is not None:
                raise ValidationPlatformError(
                    "Error details are only permitted when job status is 'failed'.",
                    error_code="INVALID_JOB_ERROR_DETAIL",
                    status_code=422,
                )

            now = datetime.now(UTC)
            job.status = payload.status
            job.stage = payload.stage
            if payload.status == "processing" and job.started_at is None:
                job.started_at = now
            if payload.status in {"ready", "failed"}:
                job.completed_at = now
            if payload.error is not None:
                job.error_code = payload.error.error_code
                job.error_message = payload.error.message

            doc = session.get(DocumentRecord, job.document_id)
            if doc is not None and doc.workspace_id == ws.workspace_id:
                doc.processing_state = payload.status
                doc.error_message = payload.error.message if payload.error else None
                doc.updated_at = now

            session.commit()
            session.refresh(job)
            return _to_processing_job(job)


def build_sqlite_document_service(
    sqlite_path: str,
    storage_root: str,
    max_upload_size_bytes: int,
    index_manager: WorkspaceIndexManager | None = None,
) -> SQLiteDocumentService:
    """Construct a SQLiteDocumentService backed by SQLite and isolated local storage."""
    session_factory = get_sqlite_session_factory(sqlite_path)
    return SQLiteDocumentService(
        session_factory=session_factory,
        storage_root=storage_root,
        max_upload_size_bytes=max_upload_size_bytes,
        index_manager=index_manager,
    )
