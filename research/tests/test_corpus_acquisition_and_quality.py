"""Automated offline tests for P7-R2 corpus acquisition, licensing, quality, and splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz
import httpx
import pytest
from pydantic import ValidationError

from research.corpus import (
    CorpusCandidateRecord,
    CorpusDocumentEntry,
    ExtractionQualityReport,
    LocalCorpusManifest,
    acquire_pdf,
    assess_pdf_quality,
    assign_provisional_splits,
    validate_local_pdf_path,
)


def _make_pdf_bytes(text: str = "Battery energy capacity is 250 kWh across 3 cells. " * 20) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), text)
    data = doc.tobytes()
    doc.close()
    return data


def _cand(
    *,
    doc_id: str = "doc_1",
    family_id: str = "fam_1",
    redistribution: str = "permitted",
    eligibility: str = "eligible",
    multi_doc_group: str | None = None,
) -> CorpusCandidateRecord:
    return CorpusCandidateRecord(
        document_id=doc_id,
        document_family_id=family_id,
        title=f"Title {doc_id}",
        author_or_org="NIST",
        publication_year=2025,
        publisher="NIST",
        domain="cybersecurity",
        landing_page_url=f"https://example.org/{doc_id}",
        pdf_url=f"https://example.org/{doc_id}.pdf",
        access_date="2026-12-26",
        license_id="US-Gov-Public-Domain-17USC105",
        license_evidence_url="https://example.org/license",
        license_notice="Public domain work.",
        attribution_requirements="Cite NIST.",
        redistribution_status=redistribution,  # type: ignore[arg-type]
        eligibility_status=eligibility,  # type: ignore[arg-type]
        eligibility_justification="Test justification.",
        multi_doc_group=multi_doc_group,
    )


def test_valid_acquisition_idempotence_and_changed_upstream(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes()
    sha = hashlib.sha256(pdf_bytes).hexdigest()
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=pdf_bytes))
    client = httpx.Client(transport=transport)

    dest = tmp_path / "doc_1.pdf"
    res1 = acquire_pdf(
        document_id="doc_1",
        pdf_url="https://example.org/doc_1.pdf",
        dest_path=dest,
        expected_sha256=sha,
        client=client,
    )
    assert res1.success is True
    assert res1.status == "downloaded"
    assert res1.sha256 == sha

    # Idempotent cached verification
    res2 = acquire_pdf(
        document_id="doc_1",
        pdf_url="https://example.org/doc_1.pdf",
        dest_path=dest,
        expected_sha256=sha,
        client=client,
    )
    assert res2.success is True
    assert res2.status == "cached_verified"

    # Changed upstream checksum refuses silent replacement
    res3 = acquire_pdf(
        document_id="doc_1",
        pdf_url="https://example.org/doc_1.pdf",
        dest_path=dest,
        expected_sha256="0" * 64,
        client=client,
    )
    assert res3.success is False
    assert res3.status == "changed_upstream"


def test_non_pdf_timeout_and_http_failure(tmp_path: Path) -> None:
    html_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"<html>no</html>"))
    )
    r_html = acquire_pdf(
        document_id="d_html",
        pdf_url="https://example.org/d.pdf",
        dest_path=tmp_path / "d.pdf",
        client=html_client,
    )
    assert r_html.success is False
    assert "signature missing" in (r_html.error or "")

    def _timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    timeout_client = httpx.Client(transport=httpx.MockTransport(_timeout_handler))
    r_to = acquire_pdf(
        document_id="d_to",
        pdf_url="https://example.org/d.pdf",
        dest_path=tmp_path / "d2.pdf",
        max_retries=1,
        client=timeout_client,
    )
    assert r_to.success is False
    assert "timed out" in (r_to.error or "")


def test_licensing_gates_and_local_path_safety(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        _cand(redistribution="uncertain", eligibility="eligible")
    with pytest.raises(ValidationError):
        CorpusCandidateRecord(
            document_id="d",
            document_family_id="f",
            title="t",
            author_or_org="a",
            publication_year=2025,
            publisher="p",
            domain="d",
            landing_page_url="https://example.org",
            pdf_url="https://example.org/a.pdf",
            access_date="2026-12-26",
            license_id="",  # Missing license metadata
            license_evidence_url="https://example.org/l",
            license_notice="n",
            attribution_requirements="r",
            redistribution_status="permitted",
            eligibility_status="eligible",
            eligibility_justification="j",
        )

    with pytest.raises(ValueError, match="Path traversal"):
        validate_local_pdf_path(tmp_path, "../../etc/passwd")
    assert validate_local_pdf_path(tmp_path, "sub/doc.pdf").is_relative_to(tmp_path.resolve())


def test_quality_assessment_extraction_failure_and_manifest_integrity(tmp_path: Path) -> None:
    valid_pdf = tmp_path / "valid.pdf"
    valid_pdf.write_bytes(_make_pdf_bytes())
    qual, norm_sha = assess_pdf_quality(valid_pdf, "doc_1", 1)
    assert qual.valid_pdf is True
    assert qual.quality_eligible is True
    assert qual.has_numbers is True
    assert qual.has_units is True
    assert norm_sha is not None

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot-a-real-pdf")
    q_bad, sha_bad = assess_pdf_quality(corrupt_pdf, "doc_bad", 1)
    assert q_bad.valid_pdf is False
    assert q_bad.quality_eligible is False
    assert sha_bad is None

    # Manifest integrity catches duplicates, family leakage, and invalid split assignments
    e1 = CorpusDocumentEntry(
        candidate=_cand(doc_id="d1", family_id="fam_shared"),
        sha256="a" * 64,
        normalized_content_sha256="1" * 64,
        quality=qual,
        provisional_split="dev",
        final_eligible=True,
    )
    e2 = CorpusDocumentEntry(
        candidate=_cand(doc_id="d2", family_id="fam_shared"),
        sha256="a" * 64,
        normalized_content_sha256="1" * 64,
        quality=qual,
        provisional_split="held_out",
        final_eligible=True,
    )
    e_excl = CorpusDocumentEntry(
        candidate=_cand(doc_id="d3", family_id="fam_3", eligibility="excluded"),
        provisional_split="held_out",  # Invalid split for excluded doc
        final_eligible=False,
    )
    manifest = LocalCorpusManifest(
        corpus_id="c1",
        corpus_version="1.0.0",
        documents=[e1, e2, e_excl],
    )
    errs = manifest.validate_corpus_integrity()
    assert any("Duplicate PDF sha256" in e for e in errs)
    assert any("Duplicate normalized_content_sha256" in e for e in errs)
    assert any("leaks across splits" in e for e in errs)
    assert any("Ineligible document d3 assigned to split" in e for e in errs)


def test_cluster_split_assignment_and_example_manifest_roundtrip() -> None:
    qual = ExtractionQualityReport(
        valid_pdf=True,
        page_count=2,
        usable_text_pages=2,
        empty_pages=0,
        suspected_scanned_pages=0,
        normalized_char_count=1000,
        garbled_ratio=0.0,
        quality_eligible=True,
    )
    entries = [
        CorpusDocumentEntry(
            candidate=_cand(doc_id="m1", family_id="f1", multi_doc_group="g1"),
            sha256="1" * 64,
            normalized_content_sha256="a" * 64,
            quality=qual,
            final_eligible=True,
        ),
        CorpusDocumentEntry(
            candidate=_cand(doc_id="m2", family_id="f2", multi_doc_group="g1"),
            sha256="2" * 64,
            normalized_content_sha256="b" * 64,
            quality=qual,
            final_eligible=True,
        ),
        CorpusDocumentEntry(
            candidate=_cand(doc_id="s3", family_id="f3"),
            sha256="3" * 64,
            normalized_content_sha256="c" * 64,
            quality=qual,
            final_eligible=True,
        ),
        CorpusDocumentEntry(
            candidate=_cand(doc_id="ex4", family_id="f4", eligibility="excluded"),
            final_eligible=False,
        ),
    ]
    assigned, stats = assign_provisional_splits(entries, seed=42, dev_fraction=0.5)
    assert assigned[0].provisional_split == assigned[1].provisional_split
    assert assigned[3].provisional_split == "excluded"
    assert stats["total_clusters"] == 2

    ex_path = Path(__file__).resolve().parents[1] / "corpus" / "corpus_manifest.example.json"
    loaded = LocalCorpusManifest.model_validate(json.loads(ex_path.read_text(encoding="utf-8")))
    assert loaded.validate_corpus_integrity() == []
