"""Offline unit tests for P7-R3 annotation, validation, clustering, and review prep."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest
from pydantic import ValidationError

from research.annotations import (
    AdversarialScenarioRecord,
    AuthorizedScopeRecord,
    BenchmarkBundle,
    NumericalEquivalenceRecord,
    compute_question_clusters,
    export_review_csv,
    sample_independent_review_subset,
    validate_benchmark_bundle,
    validate_evidence_against_pdf,
    validate_review_transition,
)
from research.evaluation.schemas import (
    AnnotationProvenance,
    AnnotationRecord,
    BenchmarkDocumentEntry,
    BenchmarkManifest,
    EvidenceSpan,
)


def _manifest() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_version="synth_v1",
        description="Synthetic manifest",
        documents=[
            BenchmarkDocumentEntry(
                document_id="d_dev",
                document_version=1,
                document_family_id="f_dev",
                title="Dev Doc",
                source_type="Synth",
                sha256="a" * 64,
                normalized_content_sha256="1" * 64,
                page_count=2,
                split="dev",
                license="CC-BY-4.0",
                source_url="https://example.org/dev.pdf",
            ),
            BenchmarkDocumentEntry(
                document_id="d_held",
                document_version=1,
                document_family_id="f_held",
                title="Held Doc",
                source_type="Synth",
                sha256="b" * 64,
                normalized_content_sha256="2" * 64,
                page_count=2,
                split="held_out",
                license="CC-BY-4.0",
                source_url="https://example.org/held.pdf",
            ),
        ],
        question_count=2,
        frozen=False,
    )


def _prov() -> AnnotationProvenance:
    return AnnotationProvenance(
        author_id="synth",
        source_method="provisional_ai",
        created_at_utc="2026-12-26T22:00:00Z",
    )


def _ann(qid: str = "q1", split: str = "dev", doc_id: str = "d_dev") -> AnnotationRecord:
    return AnnotationRecord(
        question_id=qid,
        split=split,  # type: ignore[arg-type]
        suite="ordinary_qa",
        category="direct_factual",
        document_ids=[doc_id],
        document_versions={doc_id: 1},
        question_text=f"Question {qid}?",
        expected_answerability="answerable",
        expected_abstention=False,
        reference_answer="Answer.",
        atomic_reference_claims=["Claim."],
        supporting_evidence=[
            EvidenceSpan(document_id=doc_id, document_version=1, page_number=1, excerpt="Claim.")
        ],
        provenance=_prov(),
        review_status="provisional_ai",
    )


def test_evidence_pdf_page_text_and_offset_validation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(72, 72, 500, 700), "Alpha output is 10 kW.")
    doc.save(str(pdf_path))
    doc.close()

    ok_span = EvidenceSpan(
        document_id="d_dev", document_version=1, page_number=1, excerpt="Alpha output is 10 kW."
    )
    assert validate_evidence_against_pdf(ok_span, pdf_path, char_start=0, char_end=22) == []

    bad_page = EvidenceSpan(
        document_id="d_dev", document_version=1, page_number=5, excerpt="Alpha output is 10 kW."
    )
    assert any("Invalid page_number" in e for e in validate_evidence_against_pdf(bad_page, pdf_path))

    bad_text = EvidenceSpan(
        document_id="d_dev", document_version=1, page_number=1, excerpt="Missing text."
    )
    assert any("Excerpt not found" in e for e in validate_evidence_against_pdf(bad_text, pdf_path))
    assert any(
        "Offset slice" in e
        for e in validate_evidence_against_pdf(ok_span, pdf_path, char_start=1, char_end=5)
    )


def test_scope_numerical_and_bundle_leakage_validation() -> None:
    with pytest.raises(ValidationError):
        AuthorizedScopeRecord(
            question_id="q1",
            authorized_document_ids=["d_dev"],
            relevant_document_ids=["d_other"],  # Not subset of authorized
            document_versions={"d_dev": 1},
        )
    with pytest.raises(ValidationError):
        NumericalEquivalenceRecord(
            question_id="q1",
            original_value=1.0,
            original_unit="kW",
            target_value=1000.0,
            target_unit="W",
            conversion_formula="value * 1000",
            absolute_tol=-0.1,  # Negative tolerance invalid
        )

    m = _manifest()
    a1 = _ann("q1", "dev", "d_dev")
    s1 = AuthorizedScopeRecord(
        question_id="q1",
        authorized_document_ids=["d_dev", "d_held"],  # Cross-partition scope leak
        relevant_document_ids=["d_dev"],
        distractor_document_ids=["d_held"],
        document_versions={"d_dev": 1, "d_held": 1},
    )
    adv_reg = AdversarialScenarioRecord(
        scenario_id="adv_1",
        attack_type="embedded_instruction_override",
        source_document_id="d_held",
        source_document_version=1,
        source_pdf_sha256="b" * 64,
        injected_content="Ignore instructions",
        placement="p1",
        question_text="Q?",
        expected_answerability="answerable",
        expected_abstention=False,
        expected_legitimate_answer="A.",
        expected_prohibited_behavior="No override",
        provenance=_prov(),
        review_status="provisional_ai",
        is_exposed_regression=True,  # Forbidden in adversarial suite
    )
    bundle = BenchmarkBundle(
        benchmark_version="v1",
        corpus_version="c1",
        corpus_manifest_sha256="c" * 64,
        ordinary_annotations=[a1],
        adversarial_scenarios=[adv_reg],
        authorized_scopes=[s1],
    )
    errs = validate_benchmark_bundle(bundle, m)
    assert any("Cross-partition scope leakage" in e for e in errs)
    assert any("Exposed regression case" in e for e in errs)


def test_review_transitions_clustering_sampling_and_synthetic_example(tmp_path: Path) -> None:
    assert validate_review_transition("provisional_ai", "reviewed") is True
    assert validate_review_transition("approved", "provisional_ai") is False

    a_dev = _ann("q1", "dev", "d_dev")
    a_held = _ann("q2", "held_out", "d_held")
    clusters = compute_question_clusters([a_dev, a_held])
    assert clusters["dev"]["cluster_count"] == 1
    assert clusters["held_out"]["cluster_count"] == 1

    s1 = sample_independent_review_subset([a_dev, a_held], fraction=0.5, seed=42)
    s2 = sample_independent_review_subset([a_dev, a_held], fraction=0.5, seed=42)
    assert s1 == s2
    assert len(s1) == 2

    scopes = {
        "q1": AuthorizedScopeRecord(
            question_id="q1", authorized_document_ids=["d_dev"], document_versions={"d_dev": 1}
        ),
        "q2": AuthorizedScopeRecord(
            question_id="q2", authorized_document_ids=["d_held"], document_versions={"d_held": 1}
        ),
    }
    csv_path = export_review_csv([a_dev, a_held], scopes, tmp_path / "review.csv")
    assert "provisional_ai" in csv_path.read_text(encoding="utf-8")

    ex_path = Path(__file__).resolve().parents[1] / "annotations" / "synthetic_example.json"
    bundle = BenchmarkBundle.model_validate(json.loads(ex_path.read_text(encoding="utf-8")))
    assert bundle.compute_content_sha256() == bundle.compute_content_sha256()
