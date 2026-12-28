"""Regression tests for P7-R5-C context packing, consistency, and metric reconciliation."""

from __future__ import annotations

from intelligence.generation.context_builder import EvidenceContextBuilder
from intelligence.pipeline.contracts import EvidenceReference, RetrievedEvidence
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.verification.consistency import (
    build_nli_unit_equivalence_note,
    check_claim_consistency,
)
from research.evaluation.metrics import (
    compute_citation_and_answer_metrics,
    compute_recovery_metrics,
)
from research.evaluation.schemas import ExperimentResultRecord, RunProvenanceMetadata


def test_context_builder_packs_five_standard_chunks_within_2048() -> None:
    builder = EvidenceContextBuilder(max_context_tokens=2048, output_reserve_tokens=512)
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_test", authorized_document_ids=["doc_1"]
    )
    hits = [
        RetrievedEvidence(
            query_id="q_test",
            retrieval_config_id="dense_top5",
            score_semantics="cosine_similarity_higher_is_better",
            rank=i,
            score=0.9 - 0.05 * i,
            retrieval_method="dense",
            evidence=EvidenceReference(
                evidence_id=f"ev_{i}",
                document_id="doc_1",
                document_version=1,
                chunk_id=f"chk_{i}",
                page_number=i,
                original_text=("Standard technical evidence prose about battery thermal stability. " * 9).strip(),
            ),
        )
        for i in range(1, 6)
    ]
    built = builder.build(
        question_text="What does doc_1 report about battery thermal stability?",
        retrieved_evidence=hits,
        authorization_scope=scope,
    )
    assert len(built.included_evidence) == 5
    assert len(built.skipped_evidence_ids) == 0


def test_consistency_handles_doc_labels_voltage_neg_zero_and_unit_note() -> None:
    res_doc = check_claim_consistency(
        "NIST FIPS 199 (p. 2) defines security categorization.",
        ["Security categorization is defined for federal information systems."],
    )
    assert res_doc.passed and not res_doc.contradiction_detected

    res_volt = check_claim_consistency(
        "Battery goals specify +25V +0/-6 volts and -25V +6/-0 volts.",
        ["Battery goals are +25V +0/-6 volts and -25V +6/-0 volts."],
    )
    assert res_volt.passed and not res_volt.contradiction_detected

    note = build_nli_unit_equivalence_note(
        "The reported value of 330.0 °C expressed in K is 603.15 K.",
        "Conveniently, molten salt thermal batteries operate near 330.0 °C.",
    )
    assert "330 C = 603.15 K" in note


def test_reconciled_metrics_do_not_treat_unjudged_as_zero() -> None:
    prov = RunProvenanceMetadata(
        git_commit="abc1234",
        dataset_version="provisional_v0.1.0",
        manifest_sha256="a" * 64,
        embedding_model_revision="rev1",
        generator_model_digest="qwen3:1.7b",
        verifier_model_revision="rev2",
        prompt_version="qa_rag_v1",
        hardware_summary="local",
        seed=42,
        executed_at_utc="2026-12-28T06:00:00Z",
        inference_calls=1,
        retry_count=0,
    )
    rec = ExperimentResultRecord(
        experiment_id="exp1",
        experiment_group="E",
        question_id="q1",
        split="dev",
        document_ids=["doc_1"],
        abstained=False,
        expected_abstention=False,
        answer_correct=None,
        retained_claims_count=2,
        supported_claims_count=0,
        supported_claims_judged=False,
        cited_claims_count=2,
        valid_citations_count=2,
        total_citations_count=2,
        retrieval_ms=10.0,
        generation_ms=100.0,
        verification_ms=20.0,
        recovery_ms=50.0,
        total_ms=180.0,
        recovery_attempted=True,
        recovery_executed=True,
        recovery_succeeded=True,
        recovery_ground_truth_correct=False,
        recovery_ground_truth_judged=False,
        provenance=prov,
    )
    cit_m = compute_citation_and_answer_metrics([rec])
    assert cit_m["micro_supported_claim_precision"] is None
    assert cit_m["micro_unsupported_claim_rate"] is None
    assert cit_m["unconditional_answer_correctness"] is None

    rec_m = compute_recovery_metrics([rec])
    assert rec_m["recovery_attempted_count"] == 1
    assert rec_m["recovery_produced_answer_count"] == 1
    assert rec_m["recovery_failed_count"] == 0
    assert rec_m["recovery_success_rate"] is None
