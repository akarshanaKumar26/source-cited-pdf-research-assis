"""Typed interface for PDF text extraction."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import PageExtraction
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class PDFExtractor(Protocol):
    """Extracts page-aware text from a local PDF file."""

    def extract_pages(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> list[PageExtraction]:
        """Extract 1-based physical pages from a PDF."""
        ...


class UnimplementedPDFExtractor:
    """Phase 1 placeholder that fails explicitly until Phase 2 implementation."""

    def extract_pages(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> list[PageExtraction]:
        raise NotImplementedCapabilityError("pdf_extraction")
