"""P7-R2 corpus candidate, quality, provenance, and manifest schemas."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from research.evaluation.schemas import BenchmarkDocumentEntry

EligibilityStatus = Literal["eligible", "excluded", "unresolved"]
RedistributionStatus = Literal["permitted", "research_only", "uncertain", "restricted"]
CorpusSplit = Literal["dev", "held_out", "excluded"]


class CorpusCandidateRecord(BaseModel):
    """Full source, licensing, and eligibility record for a candidate PDF."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    document_family_id: str = Field(min_length=1)
    document_version: int = Field(default=1, ge=1)
    title: str = Field(min_length=1)
    author_or_org: str = Field(min_length=1)
    publication_year: int = Field(ge=1900, le=2100)
    publisher: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    language: str = Field(default="en", min_length=2)
    landing_page_url: str = Field(min_length=1)
    pdf_url: str = Field(min_length=1)
    access_date: str = Field(min_length=1)
    license_id: str = Field(min_length=1)
    license_evidence_url: str = Field(min_length=1)
    license_notice: str = Field(min_length=1)
    attribution_requirements: str = Field(min_length=1)
    redistribution_status: RedistributionStatus
    third_party_concerns: str = Field(default="none_identified")
    eligibility_status: EligibilityStatus
    eligibility_justification: str = Field(min_length=1)
    suitability_tags: list[str] = Field(default_factory=list)
    multi_doc_group: str | None = None

    @model_validator(mode="after")
    def _validate_licensing_gate(self) -> CorpusCandidateRecord:
        if self.eligibility_status == "eligible" and self.redistribution_status in {
            "uncertain",
            "restricted",
        }:
            raise ValueError(
                "Documents with uncertain or restricted redistribution cannot be marked eligible"
            )
        return self


class ExtractionQualityReport(BaseModel):
    """Read-only quality assessment derived from PyMuPDFExtractor + Normalizer."""

    model_config = ConfigDict(extra="forbid")

    valid_pdf: bool
    encrypted: bool = False
    page_count: int = Field(ge=0)
    usable_text_pages: int = Field(ge=0)
    empty_pages: int = Field(ge=0)
    suspected_scanned_pages: int = Field(ge=0)
    normalized_char_count: int = Field(ge=0)
    garbled_ratio: float = Field(ge=0.0, le=1.0)
    has_numbers: bool = False
    has_units: bool = False
    extraction_error: str | None = None
    quality_eligible: bool
    exclusion_reason: str | None = None


class CorpusDocumentEntry(BaseModel):
    """Acquired document record linking provenance, checksums, quality, and split."""

    model_config = ConfigDict(extra="forbid")

    candidate: CorpusCandidateRecord
    local_rel_path: str | None = None
    file_size_bytes: int = Field(default=0, ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    normalized_content_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    quality: ExtractionQualityReport | None = None
    provisional_split: CorpusSplit = "excluded"
    final_eligible: bool = False
    exclusion_reason: str | None = None

    def to_benchmark_document_entry(self) -> BenchmarkDocumentEntry:
        """Convert an eligible dev/held_out entry into BenchmarkDocumentEntry."""
        if not self.final_eligible or self.provisional_split == "excluded":
            raise ValueError(f"Document {self.candidate.document_id} is not benchmark-eligible")
        if self.sha256 is None or self.normalized_content_sha256 is None or self.quality is None:
            raise ValueError(f"Document {self.candidate.document_id} lacks checksums or quality")
        return BenchmarkDocumentEntry(
            document_id=self.candidate.document_id,
            document_version=self.candidate.document_version,
            document_family_id=self.candidate.document_family_id,
            title=self.candidate.title,
            source_type=self.candidate.publisher,
            sha256=self.sha256,
            normalized_content_sha256=self.normalized_content_sha256,
            page_count=self.quality.page_count,
            split=self.provisional_split,
            license=self.candidate.license_id,
            source_url=self.candidate.pdf_url,
            is_exposed_regression=False,
        )


class LocalCorpusManifest(BaseModel):
    """Machine-readable corpus manifest (stored locally; synthetic example tracked)."""

    model_config = ConfigDict(extra="forbid")

    corpus_id: str = Field(min_length=1)
    corpus_version: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    documents: list[CorpusDocumentEntry] = Field(default_factory=list)

    def compute_corpus_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonicalized manifest JSON."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def validate_corpus_integrity(self) -> list[str]:
        """Validate uniqueness, family split isolation, and eligibility invariants."""
        errors: list[str] = []
        seen_ids: set[str] = set()
        seen_sha: dict[str, str] = {}
        seen_norm_sha: dict[str, str] = {}
        family_splits: dict[str, set[CorpusSplit]] = {}

        for entry in self.documents:
            did = entry.candidate.document_id
            if did in seen_ids:
                errors.append(f"Duplicate document_id: {did}")
            seen_ids.add(did)

            if entry.final_eligible and entry.provisional_split == "excluded":
                errors.append(f"Eligible document {did} has provisional_split='excluded'")
            if not entry.final_eligible and entry.provisional_split != "excluded":
                errors.append(
                    f"Ineligible document {did} assigned to split {entry.provisional_split}"
                )
            if entry.final_eligible and entry.candidate.eligibility_status != "eligible":
                errors.append(
                    f"Document {did} marked final_eligible despite candidate status "
                    f"{entry.candidate.eligibility_status}"
                )

            if entry.sha256 is not None:
                if entry.sha256 in seen_sha and entry.final_eligible:
                    errors.append(
                        f"Duplicate PDF sha256 between {seen_sha[entry.sha256]} and {did}"
                    )
                if entry.final_eligible:
                    seen_sha[entry.sha256] = did

            if entry.normalized_content_sha256 is not None:
                if entry.normalized_content_sha256 in seen_norm_sha and entry.final_eligible:
                    errors.append(
                        f"Duplicate normalized_content_sha256 between "
                        f"{seen_norm_sha[entry.normalized_content_sha256]} and {did}"
                    )
                if entry.final_eligible:
                    seen_norm_sha[entry.normalized_content_sha256] = did

            if entry.provisional_split != "excluded":
                family_splits.setdefault(entry.candidate.document_family_id, set()).add(
                    entry.provisional_split
                )

        for fam, splits in family_splits.items():
            if len(splits) > 1:
                errors.append(f"Document family {fam} leaks across splits: {sorted(splits)}")

        return errors
