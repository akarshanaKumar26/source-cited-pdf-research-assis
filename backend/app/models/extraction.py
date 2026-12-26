"""SQLAlchemy ORM models for durable local SQLite extraction and chunk persistence."""

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.workspace import Base


class ExtractedPageRecord(Base):
    """Persisted canonical PageExtraction record scoped to workspace, document, and version."""

    __tablename__ = "extracted_pages"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "document_id",
            "document_version",
            "page_number",
            name="uq_extracted_pages_ws_doc_ver_page",
        ),
        CheckConstraint("document_version >= 1", name="ck_extracted_pages_doc_ver"),
        CheckConstraint("page_number >= 1", name="ck_extracted_pages_page_num"),
        CheckConstraint("char_count >= 0", name="ck_extracted_pages_char_count"),
        Index(
            "ix_extracted_pages_lookup",
            "workspace_id",
            "document_id",
            "document_version",
            "page_number",
        ),
    )

    page_record_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("workspaces.workspace_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    contract_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0.0")
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    extractor_name: Mapped[str] = mapped_column(String(64), nullable=False)
    extractor_version: Mapped[str] = mapped_column(String(64), nullable=False)
    is_empty_text: Mapped[bool] = mapped_column(Boolean, nullable=False)
    suspected_scanned: Mapped[bool] = mapped_column(Boolean, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )


class TextChunkRecord(Base):
    """Persisted canonical TextChunk record scoped to workspace, document, and version."""

    __tablename__ = "text_chunks"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "document_id",
            "document_version",
            "chunk_id",
            name="uq_text_chunks_ws_doc_ver_chunk_id",
        ),
        UniqueConstraint(
            "workspace_id",
            "document_id",
            "document_version",
            "page_number",
            "chunk_index",
            name="uq_text_chunks_ws_doc_ver_page_idx",
        ),
        CheckConstraint("document_version >= 1", name="ck_text_chunks_doc_ver"),
        CheckConstraint("page_number >= 1", name="ck_text_chunks_page_num"),
        CheckConstraint("chunk_index >= 0", name="ck_text_chunks_chunk_idx"),
        CheckConstraint("token_count >= 0", name="ck_text_chunks_token_count"),
        CheckConstraint("char_start >= 0 AND char_end >= char_start", name="ck_text_chunks_offsets"),
        Index(
            "ix_text_chunks_lookup",
            "workspace_id",
            "document_id",
            "document_version",
            "page_number",
            "chunk_index",
        ),
    )

    chunk_record_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("workspaces.workspace_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    contract_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0.0")
    chunk_id: Mapped[str] = mapped_column(String(128), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    tokenizer_id: Mapped[str] = mapped_column(String(128), nullable=False)
    chunking_config_id: Mapped[str] = mapped_column(String(128), nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
