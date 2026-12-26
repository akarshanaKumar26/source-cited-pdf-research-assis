"""Unit tests for P7-R1 research evaluation infrastructure using synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from research.evaluation import (
    AnnotationProvenance,
    AnnotationRecord,
    BenchmarkDocumentEntry,
    BenchmarkExperimentConfig,
    BenchmarkManifest,
    EvidenceSpan,
    ExperimentResultRecord,
    RunProvenanceMetadata,
    compute_abstention_metrics,
    compute_citation_and_answer_metrics,
    compute_recovery_metrics,
    compute_retrieval_metrics,
    compute_verification_metrics,
    export_results_csv,
    export_results_json,
    generate_summary_report,
    validate_annotations_and_leakage,
)
from research.evaluation.metrics import make_seeded_rng


def _sample_manifest() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_version="synth_bench_v1",
        description="Synthetic fixture manifest for infrastructure testing.",
        documents=[
            BenchmarkDocumentEntry(
                document_id="doc_dev_1",
                document_version=1,
                title="Synthetic Dev Doc",
                source_type="synthetic_fixture",
                sha256="a" * 64,
                page_count=3,
                split="dev",
                license="CC-BY-4.0",
                source_url="https://example.org/dev.pdf",
            ),
            BenchmarkDocumentEntry(
                document_id="doc_held_1",
                document_version=1,
                title="Synthetic Held-Out Doc",
                source_type="synthetic_fixture",
                sha256="b" * 64,
                page_count=5,
                split="held_out",
                license="Public Domain",
                source_url="https://example.org/held.pdf",
            ),
        ],
        question_count=2,
        frozen=True,
    )


def _sample_annotation(
    *,
    question_id: str = "q_1",
    split: str = "held_out",
    document_id: str = "doc_held_1",
    review_status: str = "approved",
) -> AnnotationRecord:
    return AnnotationRecord(
        question_id=question_id,
        split=split,  # type: ignore[arg-type]
        suite="ordinary_qa",
        category="direct_factual",
        document_ids=[document_id],
        document_versions={document_id: 1},
        question_text="What is the reported capacity?",
        expected_answerability="answerable",
        expected_abstention=False,
        reference_answer="The capacity is 50 kWh.",
        atomic_reference_claims=["The capacity is 50 kWh."],
        required_answer_components=["50 kWh"],
        supporting_evidence=[
            EvidenceSpan(
                document_id=document_id,
                document_version=1,
                page_number=2,
                excerpt="The capacity is 50 kWh.",
            )
        ],
        provenance=AnnotationProvenance(
            author_id="member_1",
            source_method="human",
            created_at_utc="2026-12-26T15:00:00Z",
        ),
        review_status=review_status,  # type: ignore[arg-type]
    )


def test_manifest_sha256_and_leakage_detection() -> None:
    manifest = _sample_manifest()
    digest_1 = manifest.compute_manifest_sha256()
    digest_2 = manifest.compute_manifest_sha256()
    assert len(digest_1) == 64
    assert digest_1 == digest_2

    valid_ann = _sample_annotation()
    assert validate_annotations_and_leakage(manifest, [valid_ann]) == []

    # Duplicate question_id + split leakage + unapproved held_out
    dup_ann = _sample_annotation(question_id="q_1", split="dev", document_id="doc_held_1")
    unapproved = _sample_annotation(
        question_id="q_2", split="held_out", document_id="doc_held_1", review_status="provisional_ai"
    )
    errs = validate_annotations_and_leakage(manifest, [valid_ann, dup_ann, unapproved])
    assert any("Duplicate question_id" in e for e in errs)
    assert any("Split leakage" in e for e in errs)
    assert any("review_status='approved'" in e for e in errs)


def test_experiment_config_and_provenance_validation() -> None:
    with pytest.raises(ValidationError):
        BenchmarkExperimentConfig(
            experiment_id="exp_bad",
            experiment_group="C",
            dataset_version="synth_bench_v1",
            enable_verification=True,
            allow_abstention=True,
            recovery_enabled=True,  # Forbidden outside Group E
        )

    cfg_e = BenchmarkExperimentConfig(
        experiment_id="exp_e",
        experiment_group="E",
        dataset_version="synth_bench_v1",
        enable_verification=True,
        allow_abstention=True,
        recovery_enabled=True,
    )
    assert cfg_e.recovery_enabled is True


def test_metrics_undefined_handling_and_exports(tmp_path: Path) -> None:
    # Empty records must return None rather than silent 0.0
    assert compute_abstention_metrics([])["abstention_precision"] is None
    assert compute_recovery_metrics([])["recovery_success_rate"] is None
    assert compute_citation_and_answer_metrics([])["semantic_citation_support"] is None

    rng1 = make_seeded_rng(42)
    rng2 = make_seeded_rng(42)
    assert [rng1.random() for _ in range(5)] == [rng2.random() for _ in range(5)]

    prov = RunProvenanceMetadata(
        git_commit="0eea837",
        dataset_version="synth_bench_v1",
        manifest_sha256=_sample_manifest().compute_manifest_sha256(),
        embedding_model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        generator_model_digest="sha256:8f68893c",
        verifier_model_revision="a150876415327c80daeff35ca6f68f5ed8cf5c24",
        prompt_version="qa_v1",
        hardware_summary="HP Victus i5 / 24GB RAM",
        seed=42,
        executed_at_utc="2026-12-26T15:05:00Z",
        inference_calls=1,
        retry_count=0,
        latency_sources={"generation_ms": "reused", "verification_ms": "measured"},
    )
    rec = ExperimentResultRecord(
        experiment_id="exp_c",
        experiment_group="C",
        question_id="q_1",
        split="held_out",
        document_ids=["doc_held_1"],
        abstained=False,
        expected_abstention=False,
        answer_correct=True,
        answer_completeness=1.0,
        retained_claims_count=1,
        supported_claims_count=1,
        valid_citations_count=1,
        total_citations_count=1,
        gold_evidence_retrieved_at_1=1.0,
        gold_evidence_retrieved_at_3=1.0,
        gold_evidence_retrieved_at_5=1.0,
        first_gold_rank=1,
        page_evidence_accurate=True,
        retrieval_ms=12.0,
        generation_ms=1500.0,
        verification_ms=160.0,
        total_ms=1672.0,
        provenance=prov,
    )

    ret = compute_retrieval_metrics([rec])
    assert ret["mrr"] == 1.0
    ver = compute_verification_metrics(
        ["supported", "contradicted", "insufficient"],
        ["supported", "contradicted", "supported"],
    )
    assert ver["false_acceptance_rate"] == pytest.approx(0.5)
    assert ver["false_rejection_rate"] == pytest.approx(0.0)

    json_path = export_results_json([rec], tmp_path / "out.json")
    csv_path = export_results_csv([rec], tmp_path / "out.csv")
    summary = generate_summary_report([rec])
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["question_id"] == "q_1"
    assert "q_1" in csv_path.read_text(encoding="utf-8")
    assert summary["groups"]["C"]["n_queries"] == 1
