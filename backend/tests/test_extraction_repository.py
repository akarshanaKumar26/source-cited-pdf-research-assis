"""Comprehensive tests for SQLiteExtractionRepository (canonical round-trip & isolation)."""

from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.errors import NotFoundPlatformError, PlatformError, ValidationPlatformError
from backend.app.database.session import get_sqlite_session_factory
from backend.app.models.document import DocumentRecord
from backend.app.models.extraction import ExtractedPageRecord, TextChunkRecord
from backend.app.repositories.extraction_repository import build_sqlite_extraction_repository
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from backend.app.schemas.workspace import WorkspaceCreateRequest
from backend.app.services.workspace_service import build_sqlite_workspace_service


def _seed_workspace_and_doc(tmp_path: Path, name: str = "Extract WS"):
    db_path = str(tmp_path / "metadata.db")
    storage_root = str(tmp_path / "storage")
    ws_svc = build_sqlite_workspace_service(db_path, storage_root)
    ws = ws_svc.create_workspace(WorkspaceCreateRequest(name=name))
    doc_id = f"doc_{name.lower().replace(' ', '_')}_1"
    factory = get_sqlite_session_factory(db_path)
    with factory() as session:
        session.add(
            DocumentRecord(
                document_id=doc_id,
                document_version=1,
                workspace_id=ws.workspace_id,
                original_filename="paper.pdf",
                stored_filename=f"{doc_id}_v1.pdf",
                mime_type="application/pdf",
                sha256="a" * 64,
                file_size_bytes=1234,
                page_count=0,
                processing_state="pending",
            )
        )
        session.commit()
    repo = build_sqlite_extraction_repository(db_path)
    return ws.workspace_id, doc_id, repo, factory, ws_svc


def _sample_pages(doc_id: str, version: int = 1) -> list[PersistedPageExtraction]:
    return [
        PersistedPageExtraction(
            document_id=doc_id,
            document_version=version,
            page_number=2,
            raw_text="Page two\r\nraw\u00a0text.",
            normalized_text="Page two\nraw text.",
            extractor_name="pymupdf",
            extractor_version="1.25.0",
            is_empty_text=False,
            suspected_scanned=False,
            char_count=18,
        ),
        PersistedPageExtraction(
            document_id=doc_id,
            document_version=version,
            page_number=1,
            raw_text="Page one text.",
            normalized_text="Page one text.",
            extractor_name="pymupdf",
            extractor_version="1.25.0",
            is_empty_text=False,
            suspected_scanned=False,
            char_count=14,
        ),
    ]


def _sample_chunks(doc_id: str, version: int = 1) -> list[PersistedTextChunk]:
    return [
        PersistedTextChunk(
            chunk_id=f"{doc_id}_v{version}_p2_c0",
            document_id=doc_id,
            document_version=version,
            page_number=2,
            chunk_index=0,
            text="Page two\nraw text.",
            token_count=5,
            tokenizer_id="sentence-transformers/all-MiniLM-L6-v2",
            chunking_config_id="cfg_v1",
            char_start=0,
            char_end=18,
        ),
        PersistedTextChunk(
            chunk_id=f"{doc_id}_v{version}_p1_c0",
            document_id=doc_id,
            document_version=version,
            page_number=1,
            chunk_index=0,
            text="Page one text.",
            token_count=4,
            tokenizer_id="sentence-transformers/all-MiniLM-L6-v2",
            chunking_config_id="cfg_v1",
            char_start=0,
            char_end=14,
        ),
    ]


def test_round_trip_deterministic_ordering_and_version_isolation(tmp_path: Path) -> None:
    """Persist pages & chunks preserving exact canonical fields and deterministic order."""
    ws_id, doc_id, repo, factory, _ = _seed_workspace_and_doc(tmp_path, "WS Alpha")
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=1,
        pages=_sample_pages(doc_id, 1),
        chunks=_sample_chunks(doc_id, 1),
    )
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=2,
        pages=_sample_pages(doc_id, 2)[:1],
        chunks=_sample_chunks(doc_id, 2)[:1],
    )

    v1_pages = repo.list_pages(ws_id, doc_id, 1)
    assert [p.page_number for p in v1_pages] == [1, 2]
    assert v1_pages[1].raw_text == "Page two\r\nraw\u00a0text."
    assert v1_pages[1].normalized_text == "Page two\nraw text."
    assert v1_pages[1].extractor_name == "pymupdf"
    assert v1_pages[1].char_count == 18

    v1_chunks = repo.list_chunks(ws_id, doc_id, 1)
    assert [(c.page_number, c.chunk_index) for c in v1_chunks] == [(1, 0), (2, 0)]
    assert v1_chunks[0].char_start == 0
    assert v1_chunks[0].char_end == 14
    assert v1_chunks[0].token_count == 4

    # Version 2 is isolated from version 1
    assert [p.page_number for p in repo.list_pages(ws_id, doc_id, 2)] == [2]
    assert len(repo.list_chunks(ws_id, doc_id, 2)) == 1

    with factory() as session:
        doc = session.get(DocumentRecord, doc_id)
        assert doc is not None
        # DocumentRecord is at version 1 (2 pages); saving version 2 must not overwrite page_count.
        assert doc.page_count == 2


def test_workspace_isolation_idempotent_retry_and_version_replace(tmp_path: Path) -> None:
    """Block cross-workspace access and replace cleanly on retry without duplicating rows."""
    ws1, doc1, repo, factory, ws_svc = _seed_workspace_and_doc(tmp_path, "WS One")
    ws2 = ws_svc.create_workspace(WorkspaceCreateRequest(name="WS Two")).workspace_id

    repo.save_extraction_atomically(
        workspace_id=ws1,
        document_id=doc1,
        document_version=1,
        pages=_sample_pages(doc1, 1),
        chunks=_sample_chunks(doc1, 1),
    )
    # Retry same version replaces atomically (no duplicate rows)
    repo.save_extraction_atomically(
        workspace_id=ws1,
        document_id=doc1,
        document_version=1,
        pages=_sample_pages(doc1, 1),
        chunks=_sample_chunks(doc1, 1),
        replace_existing=True,
    )
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 2
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 2

    with pytest.raises(NotFoundPlatformError):
        repo.list_pages(ws2, doc1, 1)
    with pytest.raises(NotFoundPlatformError):
        repo.list_chunks(ws2, doc1, 1)

    # Identity mismatch rejected before persistence
    with pytest.raises(ValidationPlatformError) as exc_info:
        repo.save_extraction_atomically(
            workspace_id=ws1,
            document_id=doc1,
            document_version=1,
            pages=_sample_pages(doc1, 2),
            chunks=[],
        )
    assert exc_info.value.error_code == "EXTRACTION_IDENTITY_MISMATCH"


def test_rollback_and_cascade_cleanup_on_document_delete(tmp_path: Path, monkeypatch) -> None:
    """Rollback leaves zero partial records; deleting document cascades pages and chunks."""
    ws_id, doc_id, repo, factory, _ = _seed_workspace_and_doc(tmp_path, "WS Cleanup")

    def _failing_commit(self):
        raise RuntimeError("Simulated commit failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)
    with pytest.raises(PlatformError) as exc_info:
        repo.save_extraction_atomically(
            workspace_id=ws_id,
            document_id=doc_id,
            document_version=1,
            pages=_sample_pages(doc_id, 1),
            chunks=_sample_chunks(doc_id, 1),
        )
    assert exc_info.value.error_code == "EXTRACTION_PERSISTENCE_FAILED"
    monkeypatch.undo()

    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0

    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=1,
        pages=_sample_pages(doc_id, 1),
        chunks=_sample_chunks(doc_id, 1),
    )
    with factory() as session:
        doc = session.get(DocumentRecord, doc_id)
        assert doc is not None
        session.delete(doc)
        session.commit()
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0


def test_delete_methods_and_validation_rejections(tmp_path: Path) -> None:
    """Verify explicit version/document deletion helpers and canonical validation rejections."""
    ws_id, doc_id, repo, factory, _ = _seed_workspace_and_doc(tmp_path, "WS Delete")
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=1,
        pages=_sample_pages(doc_id, 1),
        chunks=_sample_chunks(doc_id, 1),
    )
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=2,
        pages=_sample_pages(doc_id, 2),
        chunks=_sample_chunks(doc_id, 2),
    )

    repo.delete_document_version(ws_id, doc_id, 1)
    assert repo.list_pages(ws_id, doc_id, 1) == []
    assert repo.list_chunks(ws_id, doc_id, 1) == []
    assert len(repo.list_pages(ws_id, doc_id, 2)) == 2

    repo.delete_document_extractions(ws_id, doc_id)
    assert repo.list_pages(ws_id, doc_id, 2) == []
    assert repo.list_chunks(ws_id, doc_id, 2) == []

    # Duplicate chunk_id rejected
    dup_chunks = [
        _sample_chunks(doc_id, 1)[0],
        _sample_chunks(doc_id, 1)[0].model_copy(update={"chunk_index": 1}),
    ]
    with pytest.raises(ValidationPlatformError) as dup_exc:
        repo.save_extraction_atomically(
            workspace_id=ws_id,
            document_id=doc_id,
            document_version=1,
            pages=_sample_pages(doc_id, 1),
            chunks=dup_chunks,
        )
    assert dup_exc.value.error_code == "DUPLICATE_CHUNK_ID"

    # Chunk referencing missing page_number rejected
    bad_page_chunk = _sample_chunks(doc_id, 1)[0].model_copy(update={"page_number": 9})
    with pytest.raises(ValidationPlatformError) as page_exc:
        repo.save_extraction_atomically(
            workspace_id=ws_id,
            document_id=doc_id,
            document_version=1,
            pages=_sample_pages(doc_id, 1)[:1],
            chunks=[bad_page_chunk],
        )
    assert page_exc.value.error_code == "INVALID_CHUNK_PAGE_REFERENCE"

    # Invalid char_end < char_start rejected
    with pytest.raises(PydanticValidationError):
        PersistedTextChunk(
            chunk_id=f"{doc_id}_v1_p1_bad",
            document_id=doc_id,
            document_version=1,
            page_number=1,
            chunk_index=0,
            text="Bad offsets",
            token_count=2,
            tokenizer_id="tok",
            chunking_config_id="cfg",
            char_start=10,
            char_end=5,
        )

    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ExtractedPageRecord)) == 0
        assert session.scalar(select(func.count()).select_from(TextChunkRecord)) == 0
