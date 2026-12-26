"""Comprehensive unit tests for P7-R1-F research evaluation infrastructure."""

from __future__ import annotations

import csv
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


def _doc(
    *,
    doc_id: str,
    split: str,
    sha: str,
    norm_sha: str,
    family_id: str,
    version: int = 1,
    exposed_reg: bool = False,
) -> BenchmarkDocumentEntry:
    return BenchmarkDocumentEntry(
        document_id=doc_id,
        document_version=version,
        document_family_id=family_id,
        title=f"Doc {doc_id}",
        source_type="synthetic_fixture",
        sha256=sha,
        normalized_content_sha256=norm_sha,
        page_count=3,
        split=split,  # type: ignore[arg-type]
        license="CC-BY-4.0",
        source_url=f"https://example.org/{doc_id}.pdf",
        is_exposed_regression=exposed_reg,
    )


def _sample_manifest() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_version="synth_bench_v1",
        description="Synthetic fixture manifest.",
        documents=[
            _doc(
                doc_id="doc_dev_1",
                split="dev",
                sha="a" * 64,
                norm_sha="1" * 64,
                family_id="fam_dev",
            ),
            _doc(
                doc_id="doc_held_1",
                split="held_out",
                sha="b" * 64,
                norm_sha="2" * 64,
                family_id="fam_held_1",
            ),
            _doc(
                doc_id="doc_held_2",
                split="held_out",
                sha="c" * 64,
                norm_sha="3" * 64,
                family_id="fam_held_2",
            ),
            _doc(
                doc_id="doc_reg_1",
                split="regression",
                sha="d" * 64,
                norm_sha="4" * 64,
                family_id="fam_reg",
                exposed_reg=True,
            ),
        ],
        question_count=2,
        frozen=True,
    )


def _ann(
    *,
    qid: str = "q_1",
    split: str = "held_out",
    doc_ids: list[str] | None = None,
    qtext: str = "What is the reported battery capacity?",
    review_status: str = "approved",
    expected_abstention: bool = False,
    answerability: str = "answerable",
    exposed_reg: bool = False,
    near_dup_flag: bool = False,
) -> AnnotationRecord:
    dids = doc_ids or ["doc_held_1"]
    return AnnotationRecord(
        question_id=qid,
        split=split,  # type: ignore[arg-type]
        suite="ordinary_qa",
        category="unanswerable" if answerability == "unanswerable" else "direct_factual",
        document_ids=dids,
        document_versions={d: 1 for d in dids},
        question_text=qtext,
        expected_answerability=answerability,  # type: ignore[arg-type]
        expected_abstention=expected_abstention,
        reference_answer="" if expected_abstention else "50 kWh.",
        atomic_reference_claims=[] if expected_abstention else ["Battery capacity is 50 kWh."],
        required_answer_components=[] if expected_abstention else ["50 kWh"],
        supporting_evidence=(
            []
            if expected_abstention
            else [
                EvidenceSpan(
                    document_id=dids[0],
                    document_version=1,
                    page_number=1,
                    excerpt="Battery capacity is 50 kWh.",
                )
            ]
        ),
        provenance=AnnotationProvenance(
            author_id="member_1",
            source_method="provisional_ai" if review_status == "provisional_ai" else "human",
            created_at_utc="2026-12-26T15:00:00Z",
        ),
        review_status=review_status,  # type: ignore[arg-type]
        is_exposed_regression=exposed_reg,
        near_duplicate_review_flag=near_dup_flag,
    )


def _prov(manifest_sha: str) -> RunProvenanceMetadata:
    return RunProvenanceMetadata(
        git_commit="302b950",
        dataset_version="synth_bench_v1",
        manifest_sha256=manifest_sha,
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


def _res(
    *,
    qid: str,
    prov: RunProvenanceMetadata,
    abstained: bool = False,
    expected_abstention: bool = False,
    answer_correct: bool | None = True,
    completeness: float | None = 1.0,
    retained: int = 1,
    supported: int = 1,
    cited_claims: int = 1,
    valid_cits: int = 1,
    total_cits: int = 1,
    dup_cits: int = 0,
    r1: float | None = 1.0,
    r3: float | None = 1.0,
    r5: float | None = 1.0,
    first_rank: int | None = 1,
    page_acc: bool | None = True,
    rec_att: bool = False,
    rec_suc: bool = False,
    rec_gt: bool = False,
    rec_fa: bool = False,
) -> ExperimentResultRecord:
    return ExperimentResultRecord(
        experiment_id="exp_c",
        experiment_group="C",
        question_id=qid,
        split="held_out",
        document_ids=["doc_held_1"],
        abstained=abstained,
        expected_abstention=expected_abstention,
        answer_correct=answer_correct,
        answer_completeness=completeness,
        retained_claims_count=retained,
        supported_claims_count=supported,
        cited_claims_count=cited_claims,
        valid_citations_count=valid_cits,
        total_citations_count=total_cits,
        duplicate_citations_count=dup_cits,
        gold_evidence_retrieved_at_1=r1,
        gold_evidence_retrieved_at_3=r3,
        gold_evidence_retrieved_at_5=r5,
        first_gold_rank=first_rank,
        page_evidence_accurate=page_acc,
        retrieval_ms=10.0,
        generation_ms=1000.0,
        verification_ms=150.0,
        recovery_ms=0.0,
        total_ms=1160.0,
        recovery_attempted=rec_att,
        recovery_succeeded=rec_suc,
        recovery_ground_truth_correct=rec_gt,
        recovery_false_acceptance=rec_fa,
        provenance=prov,
    )


# --- Dataset Validation & Leakage Prevention Tests ---


def test_identical_pdf_sha_and_identical_normalized_content_rejected() -> None:
    with pytest.raises(ValidationError, match="Identical PDF sha256"):
        BenchmarkManifest(
            dataset_version="v1",
            description="dup pdf",
            documents=[
                _doc(doc_id="d1", split="dev", sha="a" * 64, norm_sha="1" * 64, family_id="f1"),
                _doc(doc_id="d2", split="dev", sha="a" * 64, norm_sha="2" * 64, family_id="f2"),
            ],
            question_count=0,
        )

    with pytest.raises(ValidationError, match="Identical normalized_content_sha256"):
        BenchmarkManifest(
            dataset_version="v1",
            description="dup norm",
            documents=[
                _doc(doc_id="d1", split="dev", sha="a" * 64, norm_sha="1" * 64, family_id="f1"),
                _doc(doc_id="d2", split="dev", sha="b" * 64, norm_sha="1" * 64, family_id="f2"),
            ],
            question_count=0,
        )


def test_cross_split_document_versions_and_multi_doc_leakage_rejected() -> None:
    with pytest.raises(ValidationError, match="spans multiple splits"):
        BenchmarkManifest(
            dataset_version="v1",
            description="cross split fam",
            documents=[
                _doc(
                    doc_id="d1_v1",
                    split="dev",
                    sha="a" * 64,
                    norm_sha="1" * 64,
                    family_id="fam_shared",
                    version=1,
                ),
                _doc(
                    doc_id="d1_v2",
                    split="held_out",
                    sha="b" * 64,
                    norm_sha="2" * 64,
                    family_id="fam_shared",
                    version=2,
                ),
            ],
            question_count=0,
        )

    manifest = _sample_manifest()
    multi_leak = _ann(qid="q_multi", split="held_out", doc_ids=["doc_held_1", "doc_dev_1"])
    errs = validate_annotations_and_leakage(manifest, [multi_leak])
    assert any("Multi-document split leakage" in e for e in errs)
    assert any("Split leakage" in e for e in errs)


def test_duplicate_normalized_questions_provisional_and_exposed_regression() -> None:
    manifest = _sample_manifest()
    q1 = _ann(qid="q_1", qtext="What is the reported battery capacity?")
    q2 = _ann(qid="q_2", qtext="  what  is the reported   battery capacity? ")
    q_prov = _ann(
        qid="q_3",
        qtext="Different question text entirely?",
        review_status="provisional_ai",
    )
    q_reg = _ann(
        qid="q_4",
        qtext="Another distinct question?",
        exposed_reg=True,
    )
    errs = validate_annotations_and_leakage(manifest, [q1, q2, q_prov, q_reg])
    assert any("Duplicate normalized question" in e for e in errs)
    assert any("review_status='approved'" in e for e in errs)
    assert any("Exposed regression case" in e for e in errs)


def test_incomplete_provenance_rejected() -> None:
    with pytest.raises(ValidationError):
        AnnotationProvenance(author_id="", source_method="human", created_at_utc="2026-12-26")
    with pytest.raises(ValidationError):
        RunProvenanceMetadata(
            git_commit="abc1234",
            dataset_version="v1",
            manifest_sha256="a" * 64,
            embedding_model_revision="rev",
            generator_model_digest="",  # Missing model digest
            verifier_model_revision="rev",
            prompt_version="v1",
            hardware_summary="CPU",
            seed=42,
            executed_at_utc="2026-12-26T00:00:00Z",
            inference_calls=1,
            retry_count=0,
        )


# --- Metric Correctness Tests (Manually Calculable Expected Values) ---


def test_metrics_perfect_incorrect_empty_and_zero_denominators() -> None:
    # Empty predictions -> None (never silent 0.0)
    assert compute_retrieval_metrics([])["mrr"] is None
    assert compute_abstention_metrics([])["abstention_precision"] is None
    assert compute_citation_and_answer_metrics([])["micro_supported_claim_precision"] is None
    assert compute_recovery_metrics([])["recovery_success_rate"] is None

    prov = _prov("a" * 64)
    perfect = _res(qid="q1", prov=prov)
    ret_p = compute_retrieval_metrics([perfect])
    assert ret_p["evidence_recall_at_1"] == 1.0
    assert ret_p["mrr"] == 1.0
    cit_p = compute_citation_and_answer_metrics([perfect])
    assert cit_p["unconditional_answer_correctness"] == 1.0
    assert cit_p["micro_supported_claim_precision"] == 1.0

    wrong = _res(
        qid="q2",
        prov=prov,
        answer_correct=False,
        completeness=0.0,
        supported=0,
        valid_cits=0,
        r1=0.0,
        r3=0.0,
        r5=0.0,
        first_rank=None,
        page_acc=False,
    )
    cit_w = compute_citation_and_answer_metrics([wrong])
    assert cit_w["unconditional_answer_correctness"] == 0.0
    assert cit_w["micro_unsupported_claim_rate"] == 1.0
    assert cit_w["citation_reference_validity"] == 0.0


def test_metrics_all_abstained_and_abstention_precision_recall() -> None:
    prov = _prov("a" * 64)
    # 1 answerable falsely abstained, 1 unanswerable correctly abstained
    r_fp = _res(
        qid="q1",
        prov=prov,
        abstained=True,
        expected_abstention=False,
        answer_correct=None,
        completeness=None,
        retained=0,
        supported=0,
        cited_claims=0,
        valid_cits=0,
        total_cits=0,
    )
    r_tp = _res(
        qid="q2",
        prov=prov,
        abstained=True,
        expected_abstention=True,
        answer_correct=None,
        completeness=None,
        retained=0,
        supported=0,
        cited_claims=0,
        valid_cits=0,
        total_cits=0,
        r1=None,
        r3=None,
        r5=None,
        first_rank=None,
        page_acc=None,
    )
    abs_m = compute_abstention_metrics([r_fp, r_tp])
    assert abs_m["abstention_precision"] == pytest.approx(0.5)
    assert abs_m["abstention_recall"] == pytest.approx(1.0)
    assert abs_m["false_abstention_rate"] == pytest.approx(1.0)
    assert abs_m["answer_coverage"] == pytest.approx(0.0)
    assert abs_m["selective_risk"] is None

    # Abstained queries with 0 retained claims must NOT yield 1.0 claim precision
    cit_m = compute_citation_and_answer_metrics([r_fp, r_tp])
    assert cit_m["micro_supported_claim_precision"] is None
    assert cit_m["macro_supported_claim_precision"] is None
    assert cit_m["unconditional_answer_correctness"] == pytest.approx(0.5)


def test_metrics_partial_answers_micro_vs_macro_and_valid_but_unsupported_citations() -> None:
    prov = _prov("a" * 64)
    # q1: 1 retained claim, 1 supported (precision 1.0), partial completeness 0.5, duplicate cit
    q1 = _res(
        qid="q1",
        prov=prov,
        completeness=0.5,
        retained=1,
        supported=1,
        cited_claims=1,
        valid_cits=2,
        total_cits=2,
        dup_cits=1,
        first_rank=2,
    )
    # q2: 3 retained claims, 1 supported (precision 1/3), valid_cits=3 but semantic support=1/3,
    # missing citation on 1 claim (cited_claims=2)
    q2 = _res(
        qid="q2",
        prov=prov,
        answer_correct=False,
        completeness=0.5,
        retained=3,
        supported=1,
        cited_claims=2,
        valid_cits=3,
        total_cits=3,
        first_rank=4,
    )
    cit_m = compute_citation_and_answer_metrics([q1, q2])
    assert cit_m["partial_answer_rate"] == pytest.approx(1.0)
    assert cit_m["citation_reference_validity"] == pytest.approx(1.0)
    # Micro = (1+1)/(1+3) = 0.5; Macro = (1.0 + 1/3)/2 = 2/3
    assert cit_m["micro_supported_claim_precision"] == pytest.approx(0.5)
    assert cit_m["macro_supported_claim_precision"] == pytest.approx(2.0 / 3.0)
    assert cit_m["semantic_citation_support"] == pytest.approx(0.5)
    assert cit_m["citation_coverage"] == pytest.approx(3.0 / 4.0)
    assert cit_m["duplicate_evidence_reference_rate"] == pytest.approx(1.0 / 5.0)

    ret_m = compute_retrieval_metrics([q1, q2])
    assert ret_m["mrr"] == pytest.approx((0.5 + 0.25) / 2.0)


def test_metrics_recovery_uses_independent_ground_truth() -> None:
    prov = _prov("a" * 64)
    # Verifier accepted recovery (rec_suc=True), but independent ground truth is False!
    r1 = _res(
        qid="q1",
        prov=prov,
        rec_att=True,
        rec_suc=True,
        rec_gt=False,
        rec_fa=True,
    )
    r2 = _res(
        qid="q2",
        prov=prov,
        rec_att=True,
        rec_suc=True,
        rec_gt=True,
        rec_fa=False,
    )
    rec_m = compute_recovery_metrics([r1, r2])
    assert rec_m["recovery_attempt_rate"] == pytest.approx(1.0)
    assert rec_m["recovery_success_rate"] == pytest.approx(0.5)
    assert rec_m["recovery_induced_false_acceptance"] == pytest.approx(0.5)


def test_reproducibility_checksum_config_seed_and_exports(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    sha = manifest.compute_manifest_sha256()
    assert manifest.verify_manifest_checksum(sha) is True
    assert manifest.verify_manifest_checksum("0" * 64) is False

    with pytest.raises(ValidationError):
        BenchmarkExperimentConfig(
            experiment_id="bad_c",
            experiment_group="C",
            dataset_version="synth_bench_v1",
            enable_verification=True,
            allow_abstention=True,
            recovery_enabled=True,
        )

    rng1 = make_seeded_rng(123)
    rng2 = make_seeded_rng(123)
    assert [rng1.randint(0, 1000) for _ in range(5)] == [
        rng2.randint(0, 1000) for _ in range(5)
    ]

    prov = _prov(sha)
    rec = _res(qid="q_export", prov=prov)
    j_path = export_results_json([rec], tmp_path / "res.json")
    c_path = export_results_csv([rec], tmp_path / "res.csv")
    j_rows = json.loads(j_path.read_text(encoding="utf-8"))
    with c_path.open("r", encoding="utf-8") as f:
        c_rows = list(csv.DictReader(f))
    assert j_rows[0]["question_id"] == c_rows[0]["question_id"] == "q_export"
    assert float(c_rows[0]["total_ms"]) == pytest.approx(j_rows[0]["total_ms"])
    assert generate_summary_report([rec])["groups"]["C"]["n_queries"] == 1
    ver = compute_verification_metrics(["supported", "insufficient"], ["supported", "supported"])
    assert ver["false_acceptance_rate"] == pytest.approx(1.0)
