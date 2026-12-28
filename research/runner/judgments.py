"""Independent evaluation judgment workflow with blinding & deterministic checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from research.annotations.models import BenchmarkBundle

JudgeType = Literal["human", "deterministic_rule", "ai_assisted"]

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


class IndependentJudgmentRecord(BaseModel):
    """Independent judgment for one generated response, preserving provenance."""

    model_config = ConfigDict(extra="forbid")

    blind_id: str = Field(min_length=1)
    run_key: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    judge_type: JudgeType
    judge_id: str = Field(min_length=1)
    answer_correct: bool | None = None
    answer_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    partial_answer: bool | None = None
    supported_claims_count: int | None = Field(default=None, ge=0)
    numerical_correct: bool | None = None
    source_attribution_correct: bool | None = None
    page_evidence_accurate: bool | None = None
    recovery_ground_truth_correct: bool | None = None
    recovery_false_acceptance: bool | None = None
    notes: str = ""


def make_blind_id(run_key: str, *, salt: str = "p7_r5_b_blind") -> str:
    """Create a deterministic blinded ID hiding experiment group (A-E) during review."""
    return hashlib.sha256(f"{salt}:{run_key}".encode()).hexdigest()[:12]


def export_blinded_judgment_sheet(
    *,
    out_dir: Path,
    bundle: BenchmarkBundle,
    dest_csv: Path | None = None,
) -> Path:
    """Export blinded responses for independent human/rubric evaluation."""
    pred_path = out_dir / "predictions.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.jsonl not found in {out_dir}")

    ann_map = {a.question_id: a for a in bundle.ordinary_annotations}

    rows: list[dict[str, Any]] = []
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rk = obj["run_key"]
        res = obj["result"]
        qid = res["question_id"]
        ann = ann_map.get(qid)
        ref_claims = list(ann.atomic_reference_claims) if ann else []
        rows.append(
            {
                "blind_id": make_blind_id(rk),
                "question_id": qid,
                "category": ann.category if ann else "",
                "question_text": ann.question_text if ann else "",
                "expected_abstention": res["expected_abstention"],
                "abstained": res["abstained"],
                "reference_answer": ann.reference_answer if ann else "",
                "reference_claims": " | ".join(ref_claims),
                "answer_text": obj.get("answer_text", ""),
                "retained_claims_count": res["retained_claims_count"],
                "valid_citations_count": res["valid_citations_count"],
                "total_citations_count": res["total_citations_count"],
                # Blank columns for independent judges to fill:
                "judge_type": "",
                "judge_id": "",
                "answer_correct": "",
                "answer_completeness": "",
                "partial_answer": "",
                "supported_claims_count": "",
                "numerical_correct": "",
                "source_attribution_correct": "",
                "page_evidence_accurate": "",
                "notes": "",
            }
        )

    # Sort deterministically by blind_id so group order A->E is concealed
    rows.sort(key=lambda r: r["blind_id"])
    target = dest_csv or (out_dir / "blinded_judgment_sheet.csv")
    if rows:
        with target.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return target


def run_deterministic_checks(
    *,
    out_dir: Path,
    bundle: BenchmarkBundle,
) -> list[IndependentJudgmentRecord]:
    """Run conservative deterministic checks (abstention + exact numerical match)."""
    pred_path = out_dir / "predictions.jsonl"
    if not pred_path.exists():
        return []
    ann_map = {a.question_id: a for a in bundle.ordinary_annotations}
    records: list[IndependentJudgmentRecord] = []

    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rk = obj["run_key"]
        res = obj["result"]
        qid = res["question_id"]
        ann = ann_map.get(qid)
        if ann is None:
            continue

        ans_text = obj.get("answer_text", "")
        abstained = bool(res["abstained"])
        expected_abs = bool(res["expected_abstention"])
        bid = make_blind_id(rk)

        ans_correct: bool | None = None
        num_correct: bool | None = None
        completeness: float | None = None
        notes: list[str] = []

        if expected_abs:
            ans_correct = abstained
            completeness = 1.0 if abstained else 0.0
            notes.append("deterministic_abstention_check")
        elif abstained:
            # Answerable question was abstained -> answer is not correct, completeness 0.0
            ans_correct = False
            completeness = 0.0
            notes.append("deterministic_false_abstention")
        elif ann.category in {"numerical", "unit_conversion"} and ann.reference_answer:
            ref_nums = _NUM_RE.findall(ann.reference_answer.replace(",", ""))
            ans_nums = _NUM_RE.findall(ans_text.replace(",", ""))
            if len(ref_nums) == 1:
                num_correct = ref_nums[0] in ans_nums
                notes.append("deterministic_single_number_match")

        records.append(
            IndependentJudgmentRecord(
                blind_id=bid,
                run_key=rk,
                question_id=qid,
                judge_type="deterministic_rule",
                judge_id="deterministic_v1",
                answer_correct=ans_correct,
                answer_completeness=completeness,
                supported_claims_count=None,  # Never fabricate claim support without judge
                numerical_correct=num_correct,
                notes=";".join(notes),
            )
        )

    out_file = out_dir / "deterministic_judgments.jsonl"
    out_file.write_text(
        "\n".join(r.model_dump_json() for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    return records


def apply_judgments_and_coverage(
    *,
    out_dir: Path,
    judgments: list[IndependentJudgmentRecord],
) -> dict[str, Any]:
    """Merge independent judgments into predictions.jsonl without fabricating missing values."""
    pred_path = out_dir / "predictions.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.jsonl not found in {out_dir}")

    by_rk = {j.run_key: j for j in judgments}
    by_bid = {j.blind_id: j for j in judgments}

    updated_lines: list[str] = []
    total_preds = 0
    with_answer_correct = 0
    with_supported_claims = 0
    by_judge_type: dict[str, int] = {}

    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        total_preds += 1
        rk = obj["run_key"]
        j = by_rk.get(rk) or by_bid.get(make_blind_id(rk))
        if j is not None:
            by_judge_type[j.judge_type] = by_judge_type.get(j.judge_type, 0) + 1
            res = obj["result"]
            if j.answer_correct is not None:
                res["answer_correct"] = j.answer_correct
                with_answer_correct += 1
            if j.answer_completeness is not None:
                res["answer_completeness"] = j.answer_completeness
            if j.supported_claims_count is not None:
                res["supported_claims_count"] = j.supported_claims_count
                res["supported_claims_judged"] = True
                with_supported_claims += 1
            if j.page_evidence_accurate is not None:
                res["page_evidence_accurate"] = j.page_evidence_accurate
            if j.recovery_ground_truth_correct is not None:
                res["recovery_ground_truth_correct"] = j.recovery_ground_truth_correct
                res["recovery_ground_truth_judged"] = True
            if j.recovery_false_acceptance is not None:
                res["recovery_false_acceptance"] = j.recovery_false_acceptance
            obj["judgment_provenance"] = {
                "judge_type": j.judge_type,
                "judge_id": j.judge_id,
                "numerical_correct": j.numerical_correct,
                "source_attribution_correct": j.source_attribution_correct,
            }
        updated_lines.append(json.dumps(obj))

    tmp = pred_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")
    tmp.replace(pred_path)

    coverage = {
        "total_predictions": total_preds,
        "judged_answer_correct": with_answer_correct,
        "judged_supported_claims": with_supported_claims,
        "answer_correct_coverage": (
            round(with_answer_correct / total_preds, 4) if total_preds else 0.0
        ),
        "supported_claims_coverage": (
            round(with_supported_claims / total_preds, 4) if total_preds else 0.0
        ),
        "by_judge_type": by_judge_type,
    }
    (out_dir / "judgment_coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )
    return coverage
