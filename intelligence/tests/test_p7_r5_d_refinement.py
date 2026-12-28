"""Targeted regression tests for P7-R5-D refinements."""

from __future__ import annotations

import pytest

from intelligence.generation.structured_generator import OllamaAnswerGenerator
from intelligence.pipeline.errors import ContractValidationError
from intelligence.verification.consistency import (
    build_nli_unit_equivalence_note,
    check_claim_consistency,
)
from intelligence.verification.evidence_selector import (
    normalize_pdf_line_wraps,
    select_evidence_window,
)
from research.evaluation.metrics import compute_citation_and_answer_metrics
from research.evaluation.schemas import ExperimentResultRecord, RunProvenanceMetadata


def test_truncated_json_detection_and_fabricated_id_rejection() -> None:
    with pytest.raises(ContractValidationError, match="truncated"):
        OllamaAnswerGenerator._parse_and_validate(
            '{"answer_text": "Long answer that got cut off',
            {"ev_1"},
        )
    with pytest.raises(ContractValidationError, match="unknown/unauthorized"):
        OllamaAnswerGenerator._parse_and_validate(
            '{"answer_text": "Ok", "insufficient_evidence": false, '
            '"statements": [{"statement_text": "Fact.", "cited_evidence_ids": ["ev_15"]}]}',
            {"ev_1"},
        )


def test_evidence_window_selection_and_line_wrap_normalization() -> None:
    wrapped = "The battery\nreached 152 days\nof continuous\ndischarge."
    assert normalize_pdf_line_wraps(wrapped) == "The battery reached 152 days of continuous discharge."

    long_text = (
        "Introductory sentence one about unrelated background. "
        "Second sentence about administrative history. "
        "Third sentence about formatting rules. "
        "Operational testing of a 5-cell battery achieved 152 days of continuous discharge. "
        "It did not fail under half-scale load. "
        "Trailing sentence six about references. "
        "Trailing sentence seven about appendices. "
        "Trailing sentence eight about acknowledgements."
    )
    win = select_evidence_window(long_text, "How many days did the 5-cell battery achieve?", max_chars=260)
    assert "152 days" in win
    assert "did not fail" in win
    assert len(win) <= 260


def test_numerical_equivalence_and_contradiction_safety() -> None:
    # Wrong conversion should NOT produce an equivalence note
    bad_note = build_nli_unit_equivalence_note(
        "The temperature is 500.0 K.",
        "The oven operated at 330.0 °C.",
    )
    assert bad_note == ""
    res_bad = check_claim_consistency(
        "The temperature is 500.0 K.",
        ["The oven operated at 330.0 °C."],
    )
    assert res_bad.contradiction_detected

    # Incompatible dimension should fail
    res_dim = check_claim_consistency(
        "Pressure reached 120 kPa.",
        ["Distance reached 120 km."],
    )
    assert not res_dim.passed


def test_canonical_partially_answered_status_metric() -> None:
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
        experiment_group="C",
        question_id="q1",
        split="dev",
        document_ids=["doc_1"],
        abstained=False,
        expected_abstention=False,
        answer_correct=None,
        answer_status="partially_answered",
        retained_claims_count=1,
        supported_claims_count=0,
        supported_claims_judged=False,
        cited_claims_count=1,
        valid_citations_count=1,
        total_citations_count=1,
        retrieval_ms=10.0,
        generation_ms=100.0,
        verification_ms=20.0,
        total_ms=130.0,
        provenance=prov,
    )
    m = compute_citation_and_answer_metrics([rec])
    assert m["partial_answer_status_rate"] == 1.0
    assert m["partial_answer_rate"] is None
