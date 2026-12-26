"""Reproducible, TLS-verified, idempotent PDF acquisition utility (P7-R2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True, slots=True)
class AcquisitionResult:
    """Outcome of acquiring a single public PDF."""

    document_id: str
    success: bool
    status: str  # "downloaded", "cached_verified", "changed_upstream", "failed"
    local_path: Path | None = None
    sha256: str | None = None
    file_size_bytes: int = 0
    error: str | None = None


def validate_local_pdf_path(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside base_dir, rejecting traversal attempts."""
    if not rel_path or Path(rel_path).is_absolute():
        raise ValueError(f"Relative path required, got: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal rejected: {rel_path!r}") from exc
    return target


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def acquire_pdf(
    *,
    document_id: str,
    pdf_url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    max_bytes: int = 25 * 1024 * 1024,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    client: httpx.Client | None = None,
) -> AcquisitionResult:
    """Download a public PDF with TLS verification, size bounds, and idempotent checks."""
    if not pdf_url.startswith("https://"):
        return AcquisitionResult(
            document_id=document_id,
            success=False,
            status="failed",
            error=f"Only https:// URLs permitted, got: {pdf_url!r}",
        )

    if dest_path.exists() and dest_path.is_file():
        existing_bytes = dest_path.read_bytes()
        existing_sha = _sha256_bytes(existing_bytes)
        if not existing_bytes.startswith(b"%PDF-"):
            return AcquisitionResult(
                document_id=document_id,
                success=False,
                status="failed",
                error="Existing local file lacks %PDF- signature.",
            )
        if expected_sha256 is not None and existing_sha != expected_sha256:
            return AcquisitionResult(
                document_id=document_id,
                success=False,
                status="changed_upstream",
                local_path=dest_path,
                sha256=existing_sha,
                file_size_bytes=len(existing_bytes),
                error=(
                    f"Existing file checksum {existing_sha} differs from expected "
                    f"{expected_sha256}; refusing silent replacement."
                ),
            )
        return AcquisitionResult(
            document_id=document_id,
            success=True,
            status="cached_verified",
            local_path=dest_path,
            sha256=existing_sha,
            file_size_bytes=len(existing_bytes),
        )

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        verify=True,
        follow_redirects=True,
        headers={"User-Agent": "SourceCitedPDFResearchAssistant/1.0 (Academic-Research)"},
    )
    last_error = "Unknown download error"
    try:
        for _ in range(max_retries + 1):
            try:
                resp = active_client.get(pdf_url)
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code} for {pdf_url}"
                    continue
                content = resp.content
                if len(content) > max_bytes:
                    return AcquisitionResult(
                        document_id=document_id,
                        success=False,
                        status="failed",
                        error=f"Download exceeded max_bytes={max_bytes} ({len(content)} bytes)",
                    )
                if not content.startswith(b"%PDF-"):
                    return AcquisitionResult(
                        document_id=document_id,
                        success=False,
                        status="failed",
                        error="Response payload is not a valid PDF (%PDF- signature missing).",
                    )
                actual_sha = _sha256_bytes(content)
                if expected_sha256 is not None and actual_sha != expected_sha256:
                    return AcquisitionResult(
                        document_id=document_id,
                        success=False,
                        status="changed_upstream",
                        sha256=actual_sha,
                        file_size_bytes=len(content),
                        error=(
                            f"Upstream checksum {actual_sha} != expected {expected_sha256}; "
                            f"refusing silent replacement."
                        ),
                    )
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
                try:
                    tmp_path.write_bytes(content)
                    tmp_path.replace(dest_path)
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                    raise
                return AcquisitionResult(
                    document_id=document_id,
                    success=True,
                    status="downloaded",
                    local_path=dest_path,
                    sha256=actual_sha,
                    file_size_bytes=len(content),
                )
            except httpx.HTTPError as exc:
                last_error = f"HTTP error: {exc}"
    finally:
        if owns_client:
            active_client.close()

    return AcquisitionResult(
        document_id=document_id,
        success=False,
        status="failed",
        error=last_error,
    )
