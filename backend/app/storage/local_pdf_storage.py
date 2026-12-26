"""Secure local filesystem storage for uploaded PDFs under workspace boundaries."""

import hashlib
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    ValidationPlatformError,
)
from backend.app.database.session import resolve_workspace_storage_root

PDF_MAGIC_BYTES = b"%PDF-"
STREAM_CHUNK_SIZE = 64 * 1024


@dataclass(frozen=True, slots=True)
class StoredPdfResult:
    """Metadata produced after streaming and finalizing a validated PDF."""

    stored_filename: str
    sha256: str
    file_size_bytes: int


def _assert_no_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValidationPlatformError(
            "Symlinks are not permitted in workspace storage paths.",
            error_code="SYMLINK_ESCAPE_DETECTED",
            status_code=422,
        )


def resolve_workspace_documents_dir(storage_root: str | Path, workspace_id: str) -> Path:
    """Resolve and validate the isolated documents directory for a workspace."""
    workspace_dir = resolve_workspace_storage_root(storage_root, workspace_id)
    _assert_no_symlink(workspace_dir)
    raw_docs_dir = workspace_dir / "documents"
    _assert_no_symlink(raw_docs_dir)
    docs_dir = raw_docs_dir.resolve()
    if not docs_dir.is_relative_to(workspace_dir) or docs_dir == workspace_dir:
        raise ValidationPlatformError(
            "Document storage path escapes workspace root.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    docs_dir.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(docs_dir)
    return docs_dir


def sanitize_original_filename(filename: str | None) -> str:
    """Validate and sanitize a client-supplied filename for display only (never for paths)."""
    if not filename or not filename.strip():
        raise ValidationPlatformError(
            "Filename is required.",
            error_code="INVALID_FILENAME",
            status_code=422,
        )
    raw = filename.strip()
    if "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw:
        raise ValidationPlatformError(
            "Filename contains disallowed path characters.",
            error_code="INVALID_FILENAME",
            status_code=422,
        )
    if not raw.lower().endswith(".pdf"):
        raise ValidationPlatformError(
            "Only PDF files (.pdf) are accepted.",
            error_code="INVALID_FILE_TYPE",
            status_code=422,
        )
    return raw[:255]


async def save_pdf_stream(
    *,
    storage_root: str | Path,
    workspace_id: str,
    document_id: str,
    document_version: int,
    upload_file: UploadFile,
    max_size_bytes: int,
) -> StoredPdfResult:
    """Stream, validate magic bytes and size, and atomically finalize a PDF upload."""
    docs_dir = resolve_workspace_documents_dir(storage_root, workspace_id)
    stored_filename = f"{document_id}_v{document_version}.pdf"
    target_path = (docs_dir / stored_filename).resolve()
    if not target_path.is_relative_to(docs_dir) or target_path.parent != docs_dir:
        raise ValidationPlatformError(
            "Target document path escapes workspace documents directory.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    if target_path.exists():
        raise ConflictPlatformError(
            "Document version already exists in storage.",
            error_code="DOCUMENT_ALREADY_EXISTS",
        )

    temp_path = (docs_dir / f"tmp_{secrets.token_hex(8)}.part").resolve()
    hasher = hashlib.sha256()
    total_bytes = 0
    header_checked = False

    try:
        with temp_path.open("wb") as out_file:
            while True:
                chunk = await upload_file.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                if not header_checked:
                    if not chunk.startswith(PDF_MAGIC_BYTES):
                        raise ValidationPlatformError(
                            "Uploaded file is not a valid PDF (invalid magic bytes).",
                            error_code="INVALID_PDF_MAGIC_BYTES",
                            status_code=422,
                        )
                    header_checked = True

                total_bytes += len(chunk)
                if total_bytes > max_size_bytes:
                    raise PlatformError(
                        error_code="UPLOAD_TOO_LARGE",
                        message="Uploaded PDF exceeds the maximum allowed size.",
                        status_code=413,
                    )
                hasher.update(chunk)
                out_file.write(chunk)

        if total_bytes == 0:
            raise ValidationPlatformError(
                "Uploaded PDF file is empty.",
                error_code="EMPTY_UPLOAD",
                status_code=422,
            )

        try:
            os.link(temp_path, target_path)
        except FileExistsError as exc:
            raise ConflictPlatformError(
                "Document version already exists in storage.",
                error_code="DOCUMENT_ALREADY_EXISTS",
            ) from exc
        finally:
            temp_path.unlink(missing_ok=True)
        return StoredPdfResult(
            stored_filename=stored_filename,
            sha256=hasher.hexdigest(),
            file_size_bytes=total_bytes,
        )
    except PlatformError:
        temp_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise PlatformError(
            error_code="STORAGE_WRITE_FAILED",
            message="Failed to write PDF to local workspace storage.",
            status_code=500,
        ) from exc


def _validate_stored_filename(stored_filename: str) -> None:
    if (
        not stored_filename
        or "/" in stored_filename
        or "\\" in stored_filename
        or ".." in stored_filename
        or "\x00" in stored_filename
        or not stored_filename.lower().endswith(".pdf")
    ):
        raise ValidationPlatformError(
            "Invalid stored document reference.",
            error_code="INVALID_DOCUMENT_REFERENCE",
            status_code=422,
        )


def delete_stored_pdf(
    storage_root: str | Path,
    workspace_id: str,
    stored_filename: str,
) -> None:
    """Safely remove a stored PDF inside workspace storage without following symlinks."""
    _validate_stored_filename(stored_filename)
    docs_dir = resolve_workspace_documents_dir(storage_root, workspace_id)
    raw_target = docs_dir / stored_filename
    _assert_no_symlink(raw_target)
    target_path = raw_target.resolve()
    if not target_path.is_relative_to(docs_dir) or target_path.parent != docs_dir:
        raise ValidationPlatformError(
            "Document path escapes workspace storage.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    target_path.unlink(missing_ok=True)


def resolve_stored_pdf_path(
    storage_root: str | Path,
    workspace_id: str,
    stored_filename: str,
) -> Path:
    """Resolve and verify readability of an existing stored PDF inside workspace storage."""
    _validate_stored_filename(stored_filename)

    docs_dir = resolve_workspace_documents_dir(storage_root, workspace_id)
    raw_target = docs_dir / stored_filename
    _assert_no_symlink(raw_target)
    target_path = raw_target.resolve()
    if not target_path.is_relative_to(docs_dir) or target_path.parent != docs_dir:
        raise ValidationPlatformError(
            "Document path escapes workspace storage.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    if not target_path.exists() or not target_path.is_file():
        raise NotFoundPlatformError(
            "Stored PDF file not found.",
            error_code="STORED_FILE_NOT_FOUND",
        )
    try:
        with target_path.open("rb") as fh:
            fh.read(1)
    except OSError as exc:
        raise PlatformError(
            error_code="STORED_FILE_UNREADABLE",
            message="Stored PDF file cannot be read.",
            status_code=500,
        ) from exc
    return target_path
