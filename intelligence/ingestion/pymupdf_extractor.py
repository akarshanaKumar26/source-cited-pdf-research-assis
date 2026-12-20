"""PyMuPDF-based local PDF text extractor (Phase 2).

Licensing Note:
    PyMuPDF (``pymupdf``) is licensed under AGPLv3 (with commercial licensing
    available from Artifex). Suitable for local research prototype execution;
    a formal licensing decision is required before public SaaS distribution.
"""

from pathlib import Path

import pymupdf

from intelligence.pipeline.contracts import PageExtraction
from intelligence.pipeline.errors import ExtractionError


class PyMuPDFExtractor:
    """Extracts 1-based physical page text from local text-based PDFs."""

    extractor_name: str = "pymupdf"

    def extract_pages(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> list[PageExtraction]:
        """Extract raw text and heuristic scanned-page flags per physical page."""
        if not pdf_path.exists() or not pdf_path.is_file():
            raise ExtractionError("PDF file does not exist or is not a readable file.")

        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            raise ExtractionError("Malformed, corrupted, or unsupported PDF file.") from exc

        try:
            if doc.needs_pass or doc.is_encrypted:
                raise ExtractionError(
                    "Encrypted or password-protected PDF documents are not supported."
                )
            if doc.page_count == 0:
                raise ExtractionError("PDF document contains zero pages.")

            extractor_version = str(getattr(pymupdf, "__version__", pymupdf.VersionBind))
            pages: list[PageExtraction] = []
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                # Extract text only; never execute embedded scripts or attachments.
                raw_text = page.get_text("text") or ""
                is_empty = len(raw_text.strip()) == 0
                has_images = len(page.get_images(full=False)) > 0
                # Heuristic only: empty text + embedded image suggests a scanned page.
                suspected_scanned = is_empty and has_images
                pages.append(
                    PageExtraction(
                        document_id=document_id,
                        document_version=document_version,
                        page_number=idx + 1,
                        raw_text=raw_text,
                        normalized_text="",
                        extractor_name=self.extractor_name,
                        extractor_version=extractor_version,
                        is_empty_text=is_empty,
                        suspected_scanned=suspected_scanned,
                        char_count=len(raw_text),
                    )
                )
            return pages
        finally:
            doc.close()
