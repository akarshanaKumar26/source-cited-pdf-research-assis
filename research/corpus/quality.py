"""Read-only PDF quality assessment using intelligence PyMuPDFExtractor & Normalizer."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.errors import ExtractionError
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from research.corpus.models import ExtractionQualityReport

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|kWh|MWh|GWh|MW|kW|GW|km|cm|mm|kg|mg|Pa|kPa|MPa|USD|million|billion)\b"
)


def assess_pdf_quality(
    pdf_path: Path,
    document_id: str,
    document_version: int = 1,
    *,
    min_usable_ratio: float = 0.5,
    min_chars: int = 500,
    max_garbled_ratio: float = 0.05,
) -> tuple[ExtractionQualityReport, str | None]:
    """Assess PDF extraction quality and compute normalized_content_sha256."""
    extractor = PyMuPDFExtractor()
    normalizer = DeterministicTextNormalizer()
    try:
        raw_pages = extractor.extract_pages(pdf_path, document_id, document_version)
    except ExtractionError as exc:
        msg = str(exc)
        return (
            ExtractionQualityReport(
                valid_pdf=False,
                encrypted="encrypted" in msg.lower() or "password" in msg.lower(),
                page_count=0,
                usable_text_pages=0,
                empty_pages=0,
                suspected_scanned_pages=0,
                normalized_char_count=0,
                garbled_ratio=0.0,
                extraction_error=msg,
                quality_eligible=False,
                exclusion_reason=f"ExtractionError: {msg}",
            ),
            None,
        )

    norm_pages = [normalizer.normalize_page(p) for p in raw_pages]
    page_count = len(norm_pages)
    empty_pages = sum(1 for p in norm_pages if p.is_empty_text)
    suspected_scanned = sum(1 for p in norm_pages if p.suspected_scanned)
    usable_pages = sum(1 for p in norm_pages if not p.is_empty_text and not p.suspected_scanned)

    combined_text = "\n\n".join(p.normalized_text for p in norm_pages if p.normalized_text)
    total_chars = len(combined_text)
    garbled_chars = combined_text.count("\ufffd") + sum(
        1 for ch in combined_text if ord(ch) < 32 and ch not in "\n\t"
    )
    garbled_ratio = (garbled_chars / total_chars) if total_chars > 0 else 0.0
    norm_sha = hashlib.sha256(combined_text.encode("utf-8")).hexdigest() if total_chars > 0 else None

    exclusion_reason: str | None = None
    if page_count == 0 or total_chars < min_chars:
        exclusion_reason = f"Insufficient extracted text ({total_chars} chars < {min_chars})"
    elif (usable_pages / page_count) < min_usable_ratio:
        exclusion_reason = (
            f"Too few usable text pages ({usable_pages}/{page_count} < {min_usable_ratio:.0%})"
        )
    elif garbled_ratio > max_garbled_ratio:
        exclusion_reason = f"Excessive garbled characters ({garbled_ratio:.2%})"

    return (
        ExtractionQualityReport(
            valid_pdf=True,
            encrypted=False,
            page_count=page_count,
            usable_text_pages=usable_pages,
            empty_pages=empty_pages,
            suspected_scanned_pages=suspected_scanned,
            normalized_char_count=total_chars,
            garbled_ratio=round(garbled_ratio, 6),
            has_numbers=bool(_NUM_RE.search(combined_text)),
            has_units=bool(_UNIT_RE.search(combined_text)),
            quality_eligible=exclusion_reason is None,
            exclusion_reason=exclusion_reason,
        ),
        norm_sha,
    )
