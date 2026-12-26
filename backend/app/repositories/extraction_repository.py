"""SQLite repository for atomic, workspace- and version-isolated extraction persistence."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    PrivacyBoundaryError,
    ValidationPlatformError,
)
from backend.app.database.session import get_sqlite_session_factory, validate_workspace_id
from backend.app.models.document import DocumentRecord
from backend.app.models.extraction import ExtractedPageRecord, TextChunkRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk


def _coerce_page(item: Any) -> PersistedPageExtraction:
    if isinstance(item, PersistedPageExtraction):
        return item
    if hasattr(item, "model_dump"):
        return PersistedPageExtraction.model_validate(item.model_dump())
    return PersistedPageExtraction.model_validate(item)


def _coerce_chunk(item: Any) -> PersistedTextChunk:
    if isinstance(item, PersistedTextChunk):
        return item
    if hasattr(item, "model_dump"):
        return PersistedTextChunk.model_validate(item.model_dump())
    return PersistedTextChunk.model_validate(item)


def _to_page_model(record: ExtractedPageRecord) -> PersistedPageExtraction:
    return PersistedPageExtraction(
        contract_version="1.0.0",
        document_id=record.document_id,
        document_version=record.document_version,
        page_number=record.page_number,
        raw_text=record.raw_text,
        normalized_text=record.normalized_text,
        extractor_name=record.extractor_name,
        extractor_version=record.extractor_version,
        is_empty_text=record.is_empty_text,
        suspected_scanned=record.suspected_scanned,
        char_count=record.char_count,
    )


def _to_chunk_model(record: TextChunkRecord) -> PersistedTextChunk:
    return PersistedTextChunk(
        contract_version="1.0.0",
        chunk_id=record.chunk_id,
        document_id=record.document_id,
        document_version=record.document_version,
        page_number=record.page_number,
        chunk_index=record.chunk_index,
        text=record.text,
        token_count=record.token_count,
        tokenizer_id=record.tokenizer_id,
        chunking_config_id=record.chunking_config_id,
        char_start=record.char_start,
        char_end=record.char_end,
    )


class SQLiteExtractionRepository:
    """Durable SQLite persistence for canonical PageExtraction and TextChunk records."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def _require_local_workspace_and_document(
        self,
        session: Session,
        workspace_id: str,
        document_id: str,
    ) -> tuple[WorkspaceRecord, DocumentRecord]:
        safe_ws_id = validate_workspace_id(workspace_id)
        ws = session.get(WorkspaceRecord, safe_ws_id)
        if ws is None:
            raise NotFoundPlatformError(
                "Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        if ws.privacy_mode != "local_private":
            raise PrivacyBoundaryError(
                "Only local_private workspaces are enabled.",
                error_code="CLOUD_SYNC_NOT_ENABLED",
            )
        doc = session.get(DocumentRecord, document_id)
        if doc is None or doc.workspace_id != ws.workspace_id:
            raise NotFoundPlatformError(
                "Document not found in workspace.",
                error_code="DOCUMENT_NOT_FOUND",
            )
        return ws, doc

    def save_extraction_atomically(
        self,
        *,
        workspace_id: str,
        document_id: str,
        document_version: int,
        pages: Sequence[Any],
        chunks: Sequence[Any],
        replace_existing: bool = True,
    ) -> tuple[list[PersistedPageExtraction], list[PersistedTextChunk]]:
        """Validate and atomically persist extracted pages and chunks for one version."""
        if document_version < 1:
            raise ValidationPlatformError(
                "document_version must be >= 1.",
                error_code="INVALID_DOCUMENT_VERSION",
            )

        validated_pages = [_coerce_page(p) for p in pages]
        validated_chunks = [_coerce_chunk(c) for c in chunks]

        seen_pages: set[int] = set()
        for page in validated_pages:
            if page.document_id != document_id or page.document_version != document_version:
                raise ValidationPlatformError(
                    "Extracted page document_id/document_version mismatch.",
                    error_code="EXTRACTION_IDENTITY_MISMATCH",
                )
            if page.page_number in seen_pages:
                raise ValidationPlatformError(
                    f"Duplicate page_number {page.page_number} in extraction output.",
                    error_code="DUPLICATE_PAGE_NUMBER",
                )
            seen_pages.add(page.page_number)

        seen_chunk_ids: set[str] = set()
        seen_page_indices: set[tuple[int, int]] = set()
        for chunk in validated_chunks:
            if chunk.document_id != document_id or chunk.document_version != document_version:
                raise ValidationPlatformError(
                    "Extracted chunk document_id/document_version mismatch.",
                    error_code="EXTRACTION_IDENTITY_MISMATCH",
                )
            if chunk.page_number not in seen_pages:
                raise ValidationPlatformError(
                    f"Chunk references missing page_number {chunk.page_number}.",
                    error_code="INVALID_CHUNK_PAGE_REFERENCE",
                )
            if chunk.chunk_id in seen_chunk_ids:
                raise ValidationPlatformError(
                    f"Duplicate chunk_id {chunk.chunk_id} in extraction output.",
                    error_code="DUPLICATE_CHUNK_ID",
                )
            pair = (chunk.page_number, chunk.chunk_index)
            if pair in seen_page_indices:
                raise ValidationPlatformError(
                    f"Duplicate (page_number, chunk_index) {pair} in extraction output.",
                    error_code="DUPLICATE_CHUNK_INDEX",
                )
            seen_chunk_ids.add(chunk.chunk_id)
            seen_page_indices.add(pair)

        now = datetime.now(UTC)
        with self._session_factory() as session:
            ws, doc = self._require_local_workspace_and_document(session, workspace_id, document_id)
            try:
                if replace_existing:
                    session.execute(
                        delete(TextChunkRecord).where(
                            TextChunkRecord.workspace_id == ws.workspace_id,
                            TextChunkRecord.document_id == doc.document_id,
                            TextChunkRecord.document_version == document_version,
                        )
                    )
                    session.execute(
                        delete(ExtractedPageRecord).where(
                            ExtractedPageRecord.workspace_id == ws.workspace_id,
                            ExtractedPageRecord.document_id == doc.document_id,
                            ExtractedPageRecord.document_version == document_version,
                        )
                    )
                    session.flush()

                page_rows = [
                    ExtractedPageRecord(
                        workspace_id=ws.workspace_id,
                        document_id=doc.document_id,
                        document_version=document_version,
                        contract_version=page.contract_version,
                        page_number=page.page_number,
                        raw_text=page.raw_text,
                        normalized_text=page.normalized_text,
                        extractor_name=page.extractor_name,
                        extractor_version=page.extractor_version,
                        is_empty_text=page.is_empty_text,
                        suspected_scanned=page.suspected_scanned,
                        char_count=page.char_count,
                        created_at=now,
                    )
                    for page in sorted(validated_pages, key=lambda p: p.page_number)
                ]
                chunk_rows = [
                    TextChunkRecord(
                        workspace_id=ws.workspace_id,
                        document_id=doc.document_id,
                        document_version=document_version,
                        contract_version=chunk.contract_version,
                        chunk_id=chunk.chunk_id,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        token_count=chunk.token_count,
                        tokenizer_id=chunk.tokenizer_id,
                        chunking_config_id=chunk.chunking_config_id,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        created_at=now,
                    )
                    for chunk in sorted(
                        validated_chunks, key=lambda c: (c.page_number, c.chunk_index)
                    )
                ]
                session.add_all(page_rows)
                session.add_all(chunk_rows)
                if document_version == doc.document_version:
                    doc.page_count = len(page_rows)
                    doc.updated_at = now
                session.commit()
                return [_to_page_model(r) for r in page_rows], [
                    _to_chunk_model(r) for r in chunk_rows
                ]
            except PlatformError:
                session.rollback()
                raise
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="EXTRACTION_PERSISTENCE_FAILED",
                    message="Unable to persist extracted pages and chunks.",
                    status_code=500,
                ) from exc

    def list_pages(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> list[PersistedPageExtraction]:
        """Return extracted pages ordered deterministically by page_number."""
        with self._session_factory() as session:
            ws, doc = self._require_local_workspace_and_document(session, workspace_id, document_id)
            rows = session.scalars(
                select(ExtractedPageRecord)
                .where(
                    ExtractedPageRecord.workspace_id == ws.workspace_id,
                    ExtractedPageRecord.document_id == doc.document_id,
                    ExtractedPageRecord.document_version == document_version,
                )
                .order_by(ExtractedPageRecord.page_number.asc())
            ).all()
            return [_to_page_model(row) for row in rows]

    def list_chunks(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> list[PersistedTextChunk]:
        """Return text chunks ordered deterministically by (page_number, chunk_index)."""
        with self._session_factory() as session:
            ws, doc = self._require_local_workspace_and_document(session, workspace_id, document_id)
            rows = session.scalars(
                select(TextChunkRecord)
                .where(
                    TextChunkRecord.workspace_id == ws.workspace_id,
                    TextChunkRecord.document_id == doc.document_id,
                    TextChunkRecord.document_version == document_version,
                )
                .order_by(
                    TextChunkRecord.page_number.asc(),
                    TextChunkRecord.chunk_index.asc(),
                )
            ).all()
            return [_to_chunk_model(row) for row in rows]

    def list_workspace_ready_chunks(
        self,
        workspace_id: str,
        *,
        include_document: tuple[str, int] | None = None,
    ) -> list[tuple[str, int, list[PersistedTextChunk]]]:
        """Return (document_id, document_version, chunks) for ready local_private documents.

        If ``include_document=(document_id, document_version)`` is supplied, that document
        version is also included provided it still exists in the same workspace.
        """
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            ws = session.get(WorkspaceRecord, safe_ws_id)
            if ws is None:
                raise NotFoundPlatformError(
                    "Workspace not found.",
                    error_code="WORKSPACE_NOT_FOUND",
                )
            if ws.privacy_mode != "local_private":
                raise PrivacyBoundaryError(
                    "Only local_private workspaces are enabled.",
                    error_code="CLOUD_SYNC_NOT_ENABLED",
                )

            docs = session.scalars(
                select(DocumentRecord)
                .where(
                    DocumentRecord.workspace_id == ws.workspace_id,
                    DocumentRecord.processing_state == "ready",
                )
                .order_by(DocumentRecord.document_id.asc())
            ).all()

            eligible_versions: dict[str, int] = {
                doc.document_id: doc.document_version for doc in docs
            }

            if include_document is not None:
                inc_doc_id, inc_doc_ver = include_document
                if inc_doc_ver < 1:
                    raise ValidationPlatformError(
                        "document_version must be >= 1.",
                        error_code="INVALID_DOCUMENT_VERSION",
                    )
                inc_doc = session.get(DocumentRecord, inc_doc_id)
                if inc_doc is None or inc_doc.workspace_id != ws.workspace_id:
                    raise NotFoundPlatformError(
                        "Document not found in workspace.",
                        error_code="DOCUMENT_NOT_FOUND",
                    )
                if inc_doc.document_version != inc_doc_ver:
                    raise ConflictPlatformError(
                        "Document version does not match current persisted version.",
                        error_code="DOCUMENT_VERSION_MISMATCH",
                    )
                eligible_versions[inc_doc.document_id] = inc_doc.document_version

            if not eligible_versions:
                return []

            results: list[tuple[str, int, list[PersistedTextChunk]]] = []
            for doc_id in sorted(eligible_versions):
                doc_ver = eligible_versions[doc_id]
                rows = session.scalars(
                    select(TextChunkRecord)
                    .where(
                        TextChunkRecord.workspace_id == ws.workspace_id,
                        TextChunkRecord.document_id == doc_id,
                        TextChunkRecord.document_version == doc_ver,
                    )
                    .order_by(
                        TextChunkRecord.page_number.asc(),
                        TextChunkRecord.chunk_index.asc(),
                    )
                ).all()
                results.append((doc_id, doc_ver, [_to_chunk_model(row) for row in rows]))
            return results

    def delete_document_version(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> None:
        """Delete extracted pages and chunks for one workspace/document/version."""
        with self._session_factory() as session:
            ws, doc = self._require_local_workspace_and_document(session, workspace_id, document_id)
            try:
                session.execute(
                    delete(TextChunkRecord).where(
                        TextChunkRecord.workspace_id == ws.workspace_id,
                        TextChunkRecord.document_id == doc.document_id,
                        TextChunkRecord.document_version == document_version,
                    )
                )
                session.execute(
                    delete(ExtractedPageRecord).where(
                        ExtractedPageRecord.workspace_id == ws.workspace_id,
                        ExtractedPageRecord.document_id == doc.document_id,
                        ExtractedPageRecord.document_version == document_version,
                    )
                )
                session.commit()
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="EXTRACTION_PERSISTENCE_FAILED",
                    message="Unable to delete document version extractions.",
                    status_code=500,
                ) from exc

    def delete_document_extractions(self, workspace_id: str, document_id: str) -> None:
        """Delete all extracted pages and chunks for a document across all versions."""
        with self._session_factory() as session:
            ws, doc = self._require_local_workspace_and_document(session, workspace_id, document_id)
            try:
                session.execute(
                    delete(TextChunkRecord).where(
                        TextChunkRecord.workspace_id == ws.workspace_id,
                        TextChunkRecord.document_id == doc.document_id,
                    )
                )
                session.execute(
                    delete(ExtractedPageRecord).where(
                        ExtractedPageRecord.workspace_id == ws.workspace_id,
                        ExtractedPageRecord.document_id == doc.document_id,
                    )
                )
                session.commit()
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="EXTRACTION_PERSISTENCE_FAILED",
                    message="Unable to delete document extractions.",
                    status_code=500,
                ) from exc


def build_sqlite_extraction_repository(sqlite_path: str) -> SQLiteExtractionRepository:
    """Construct a SQLiteExtractionRepository backed by the shared SQLite session factory."""
    return SQLiteExtractionRepository(get_sqlite_session_factory(sqlite_path))
