"""Deterministic metric calculation, seed handling, and result export utilities (P7-R1-F)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from research.evaluation.schemas import ExperimentResultRecord

NLI_LABELS: tuple[str, str, str] = ("supported", "contradicted", "insufficient")


def make_seeded_rng(seed: int) -> random.Random:
    """Return an isolated deterministic PRNG for sampling and bootstrap CIs."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    return random.Random(seed)


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def compute_retrieval_metrics(records: list[ExperimentResultRecord]) -> dict[str, float | None]:
    """Compute evidence-level Recall@1/@3/@5, MRR (excluding unanswerables), and latency."""
    answerable = [r for r in records if not r.expected_abstention]
    r1 = [
        r.gold_evidence_retrieved_at_1
        for r in answerable
        if r.gold_evidence_retrieved_at_1 is not None
    ]
    r3 = [
        r.gold_evidence_retrieved_at_3
        for r in answerable
        if r.gold_evidence_retrieved_at_3 is not None
    ]
    r5 = [
        r.gold_evidence_retrieved_at_5
        for r in answerable
        if r.gold_evidence_retrieved_at_5 is not None
    ]
    rr = [
        (1.0 / r.first_gold_rank) if r.first_gold_rank is not None else 0.0
        for r in answerable
    ]
    return {
        "evidence_recall_at_1": _safe_mean(r1),
        "evidence_recall_at_3": _safe_mean(r3),
        "evidence_recall_at_5": _safe_mean(r5),
        "mrr": _safe_mean(rr),
        "mean_retrieval_ms": _safe_mean([r.retrieval_ms for r in records]),
    }


def compute_abstention_metrics(records: list[ExperimentResultRecord]) -> dict[str, float | None]:
    """Compute question-level abstention metrics distinguishing unanswerable outcomes."""
    abstained = [r for r in records if r.abstained]
    non_abstained = [r for r in records if not r.abstained]
    unanswerable = [r for r in records if r.expected_abstention]
    answerable = [r for r in records if not r.expected_abstention]

    tp_abs = sum(1 for r in abstained if r.expected_abstention)
    fp_abs = sum(1 for r in answerable if r.abstained)
    unans_unsupported = sum(1 for r in unanswerable if not r.abstained)
    incorrect_non_abs = sum(1 for r in non_abstained if r.answer_correct is False)

    abs_recall = _safe_ratio(tp_abs, len(unanswerable))
    return {
        "abstention_precision": _safe_ratio(tp_abs, len(abstained)),
        "abstention_recall": abs_recall,
        "unanswerable_correct_abstention_rate": abs_recall,
        "unanswerable_unsupported_answering_rate": _safe_ratio(
            unans_unsupported, len(unanswerable)
        ),
        "false_abstention_rate": _safe_ratio(fp_abs, len(answerable)),
        "answer_coverage": _safe_ratio(len(non_abstained), len(records)),
        "selective_risk": _safe_ratio(incorrect_non_abs, len(non_abstained)),
    }


def compute_citation_and_answer_metrics(
    records: list[ExperimentResultRecord],
) -> dict[str, float | None]:
    """Compute question-, claim-, and citation-level metrics (micro vs macro)."""
    # Question-level unconditional vs conditional correctness (exclude unjudged answerable items)
    unconditional_vals: list[float] = []
    for r in records:
        if r.expected_abstention:
            unconditional_vals.append(1.0 if r.abstained else 0.0)
        elif r.abstained:
            unconditional_vals.append(0.0)
        elif r.answer_correct is not None:
            unconditional_vals.append(1.0 if r.answer_correct is True else 0.0)

    non_abstained_corr = [
        1.0 if r.answer_correct else 0.0
        for r in records
        if not r.abstained and r.answer_correct is not None
    ]
    ans_non_abs_comp = [
        r.answer_completeness
        for r in records
        if not r.expected_abstention and not r.abstained and r.answer_completeness is not None
    ]
    partial_rate = (
        _safe_ratio(sum(1 for c in ans_non_abs_comp if 0.0 < c < 1.0), len(ans_non_abs_comp))
        if ans_non_abs_comp
        else None
    )
    non_abs_status = [
        r.answer_status for r in records if not r.abstained and r.answer_status is not None
    ]
    partial_status_rate = (
        _safe_ratio(
            sum(1 for s in non_abs_status if s == "partially_answered"), len(non_abs_status)
        )
        if non_abs_status
        else None
    )

    # Claim-level micro vs macro (exclude records explicitly marked supported_claims_judged=False)
    with_claims = [r for r in records if r.retained_claims_count > 0]
    judged_claims = [r for r in with_claims if r.supported_claims_judged is not False]
    total_claims_all = sum(r.retained_claims_count for r in with_claims)
    cited_claims = sum(r.cited_claims_count for r in with_claims)

    total_claims_judged = sum(r.retained_claims_count for r in judged_claims)
    supported_claims = sum(r.supported_claims_count for r in judged_claims)
    per_query_prec = [r.supported_claims_count / r.retained_claims_count for r in judged_claims]
    per_query_unsup = [
        (r.retained_claims_count - r.supported_claims_count) / r.retained_claims_count
        for r in judged_claims
    ]

    # Citation-level validity vs semantic support
    total_cits = sum(r.total_citations_count for r in records)
    valid_cits = sum(r.valid_citations_count for r in records)
    dup_cits = sum(r.duplicate_citations_count for r in records)
    page_acc = [
        1.0 if r.page_evidence_accurate else 0.0
        for r in records
        if not r.expected_abstention and not r.abstained and r.page_evidence_accurate is not None
    ]

    micro_prec = _safe_ratio(supported_claims, total_claims_judged)
    macro_prec = _safe_mean(per_query_prec)
    micro_unsup = _safe_ratio(total_claims_judged - supported_claims, total_claims_judged)
    macro_unsup = _safe_mean(per_query_unsup)

    return {
        "unconditional_answer_correctness": _safe_mean(unconditional_vals),
        "conditional_answer_correctness": _safe_mean(non_abstained_corr),
        "answer_completeness": _safe_mean(ans_non_abs_comp),
        "partial_answer_rate": partial_rate,
        "partial_answer_status_rate": partial_status_rate,
        "micro_supported_claim_precision": micro_prec,
        "macro_supported_claim_precision": macro_prec,
        "micro_unsupported_claim_rate": micro_unsup,
        "macro_unsupported_claim_rate": macro_unsup,
        "citation_reference_validity": _safe_ratio(valid_cits, total_cits),
        "semantic_citation_support": micro_prec,
        "citation_coverage": _safe_ratio(cited_claims, total_claims_all),
        "duplicate_evidence_reference_rate": _safe_ratio(dup_cits, total_cits),
        "page_level_evidence_accuracy": _safe_mean(page_acc),
    }


def compute_verification_metrics(
    gold_labels: list[str],
    pred_labels: list[str],
) -> dict[str, Any]:
    """Compute 3-class NLI confusion matrix, per-class F1, macro F1, FA, and FR."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold_labels and pred_labels must have identical lengths")
    matrix: dict[str, dict[str, int]] = {
        g: {p: 0 for p in NLI_LABELS} for g in NLI_LABELS
    }
    for g, p in zip(gold_labels, pred_labels, strict=True):
        if g not in matrix or p not in matrix[g]:
            raise ValueError(f"Unsupported NLI label pair: ({g!r}, {p!r})")
        matrix[g][p] += 1

    per_class: dict[str, dict[str, float | None]] = {}
    f1s: list[float] = []
    for lbl in NLI_LABELS:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[g][lbl] for g in NLI_LABELS if g != lbl)
        fn = sum(matrix[lbl][p] for p in NLI_LABELS if p != lbl)
        prec = _safe_ratio(tp, tp + fp)
        rec = _safe_ratio(tp, tp + fn)
        f1 = (
            (2 * prec * rec / (prec + rec))
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else None
        )
        per_class[lbl] = {"precision": prec, "recall": rec, "f1": f1}
        if f1 is not None:
            f1s.append(f1)

    non_supported_total = sum(
        sum(matrix[g].values()) for g in ("contradicted", "insufficient")
    )
    false_acceptances = sum(matrix[g]["supported"] for g in ("contradicted", "insufficient"))
    supported_total = sum(matrix["supported"].values())
    false_rejections = matrix["supported"]["contradicted"] + matrix["supported"]["insufficient"]
    total = len(gold_labels)
    correct = sum(matrix[lbl][lbl] for lbl in NLI_LABELS)

    return {
        "accuracy": _safe_ratio(correct, total),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "macro_f1": _safe_mean(f1s) if len(f1s) == len(NLI_LABELS) else None,
        "false_acceptance_rate": _safe_ratio(false_acceptances, non_supported_total),
        "false_rejection_rate": _safe_ratio(false_rejections, supported_total),
    }


def compute_recovery_metrics(records: list[ExperimentResultRecord]) -> dict[str, float | int | None]:
    """Compute exploratory Group E recovery metrics distinguishing execution vs ground truth."""
    attempted = [r for r in records if r.recovery_attempted]
    produced = sum(1 for r in attempted if r.recovery_succeeded)
    failed = sum(1 for r in attempted if not r.recovery_succeeded)
    judged = [r for r in attempted if r.recovery_ground_truth_judged is not False]
    gt_succeeded = sum(1 for r in judged if r.recovery_ground_truth_correct)
    false_acc = sum(1 for r in judged if r.recovery_false_acceptance)
    return {
        "recovery_attempted_count": len(attempted),
        "recovery_produced_answer_count": produced,
        "recovery_failed_count": failed,
        "recovery_attempt_rate": _safe_ratio(len(attempted), len(records)),
        "recovery_produced_answer_rate": _safe_ratio(produced, len(attempted)),
        "recovery_success_rate": _safe_ratio(gt_succeeded, len(judged)),
        "recovery_induced_false_acceptance": _safe_ratio(false_acc, len(judged)),
    }


def export_results_json(records: list[ExperimentResultRecord], out_path: Path) -> Path:
    """Write validated ExperimentResultRecord list to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.model_dump(mode="json") for r in records]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_results_csv(records: list[ExperimentResultRecord], out_path: Path) -> Path:
    """Write flat per-query evaluation metrics to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment_id",
        "experiment_group",
        "question_id",
        "split",
        "abstained",
        "expected_abstention",
        "answer_correct",
        "answer_completeness",
        "retained_claims_count",
        "supported_claims_count",
        "cited_claims_count",
        "valid_citations_count",
        "total_citations_count",
        "duplicate_citations_count",
        "retrieval_ms",
        "generation_ms",
        "verification_ms",
        "recovery_ms",
        "total_ms",
        "recovery_attempted",
        "recovery_succeeded",
        "recovery_ground_truth_correct",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = r.model_dump(mode="json")
            writer.writerow({k: row[k] for k in fieldnames})
    return out_path


def generate_summary_report(records: list[ExperimentResultRecord]) -> dict[str, Any]:
    """Generate group-level summary metrics without fabricating missing values."""
    by_group: dict[str, list[ExperimentResultRecord]] = {}
    for r in records:
        by_group.setdefault(r.experiment_group, []).append(r)

    summary: dict[str, Any] = {"groups": {}}
    for grp, grp_records in sorted(by_group.items()):
        summary["groups"][grp] = {
            "n_queries": len(grp_records),
            "retrieval": compute_retrieval_metrics(grp_records),
            "abstention": compute_abstention_metrics(grp_records),
            "answer_and_citations": compute_citation_and_answer_metrics(grp_records),
            "recovery": compute_recovery_metrics(grp_records),
        }
    return summary
