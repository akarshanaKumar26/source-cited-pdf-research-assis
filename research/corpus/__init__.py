"""P7-R2 research corpus selection, acquisition, quality assessment, and splitting."""

from research.corpus.acquisition import acquire_pdf, validate_local_pdf_path
from research.corpus.models import (
    CorpusCandidateRecord,
    CorpusDocumentEntry,
    ExtractionQualityReport,
    LocalCorpusManifest,
)
from research.corpus.quality import assess_pdf_quality
from research.corpus.split import assign_provisional_splits

__all__ = [
    "CorpusCandidateRecord",
    "CorpusDocumentEntry",
    "ExtractionQualityReport",
    "LocalCorpusManifest",
    "acquire_pdf",
    "assess_pdf_quality",
    "assign_provisional_splits",
    "validate_local_pdf_path",
]
