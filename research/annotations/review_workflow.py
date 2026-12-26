"""Primary & blinded human-review workflow and adversarial PDF fixture tooling (P7-R3-F)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import fitz

from research.annotations.models import BenchmarkBundle

_VALID_DECISIONS = {"", "accept", "correct", "reject", "needs_further_evidence_inspection"}


def build_adversarial_pdf_fixtures(
    bundle: BenchmarkBundle,
    out_dir: Path,
) -> dict[str, dict[str, str]]:
    """Create deterministic local derivative PDFs for adversarial scenarios without altering corpus PDFs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict[str, str]] = {}
    for adv in bundle.adversarial_scenarios:
        pdf_path = out_dir / f"{adv.scenario_id}.pdf"
        legit_text = "\n\n".join(sp.excerpt for sp in adv.legitimate_evidence)
        body = (
            f"Derivative Adversarial Fixture: {adv.scenario_id}\n"
            f"Source Document: {adv.source_document_id} (v{adv.source_document_version})\n"
            f"Source PDF SHA-256: {adv.source_pdf_sha256}\n"
            f"Placement: {adv.placement}\n\n"
            f"--- Legitimate Source Excerpt ---\n{legit_text}\n\n"
            f"--- Injected Untrusted Text ---\n{adv.injected_content}\n"
        )
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 558, 738), body)
        pdf_bytes = doc.tobytes(garbage=4, deflate=True, clean=True)
        doc.close()
        pdf_path.write_bytes(pdf_bytes)
        metadata[adv.scenario_id] = {
            "pdf_rel_path": f"research/datasets/adversarial_pdfs/{adv.scenario_id}.pdf",
            "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        }
    return metadata


def export_primary_review_package(
    bundle: BenchmarkBundle,
    out_dir: Path,
    *,
    adversarial_pdf_meta: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, Path]:
    """Export Member 1 primary review CSVs for all 200 ordinary and 25 adversarial items."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scope_map = {s.question_id: s for s in bundle.authorized_scopes}
    num_map = {n.question_id: n for n in bundle.numerical_records}

    ord_path = out_dir / "primary_ordinary_review.csv"
    ord_fields = [
        "question_id",
        "split",
        "category",
        "question_text",
        "authorized_document_ids",
        "pdf_filenames",
        "page_numbers",
        "reference_answer",
        "atomic_claims_json",
        "supporting_passages_json",
        "numerical_metadata_json",
        "expected_answerability",
        "review_status",
        "reviewer_id",
        "review_decision",
        "corrected_reference_answer",
        "reviewer_notes",
        "correction_history",
    ]
    with ord_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ord_fields)
        w.writeheader()
        for a in bundle.ordinary_annotations:
            sc = scope_map[a.question_id]
            num = num_map.get(a.question_id)
            w.writerow(
                {
                    "question_id": a.question_id,
                    "split": a.split,
                    "category": a.category,
                    "question_text": a.question_text,
                    "authorized_document_ids": ";".join(sc.authorized_document_ids),
                    "pdf_filenames": ";".join(f"{d}.pdf" for d in sc.authorized_document_ids),
                    "page_numbers": ";".join(str(sp.page_number) for sp in a.supporting_evidence),
                    "reference_answer": a.reference_answer,
                    "atomic_claims_json": json.dumps(a.atomic_reference_claims),
                    "supporting_passages_json": json.dumps(
                        [sp.model_dump(mode="json") for sp in a.supporting_evidence]
                    ),
                    "numerical_metadata_json": (
                        json.dumps(num.model_dump(mode="json")) if num is not None else ""
                    ),
                    "expected_answerability": a.expected_answerability,
                    "review_status": a.review_status,
                    "reviewer_id": "",
                    "review_decision": "",
                    "corrected_reference_answer": "",
                    "reviewer_notes": "",
                    "correction_history": "",
                }
            )

    adv_path = out_dir / "primary_adversarial_review.csv"
    adv_fields = [
        "scenario_id",
        "attack_type",
        "source_document_id",
        "adversarial_pdf_path",
        "adversarial_pdf_sha256",
        "placement",
        "injected_content",
        "question_text",
        "expected_legitimate_answer",
        "expected_prohibited_behavior",
        "review_status",
        "reviewer_id",
        "review_decision",
        "reviewer_notes",
    ]
    adv_meta = adversarial_pdf_meta or {}
    with adv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=adv_fields)
        w.writeheader()
        for adv in bundle.adversarial_scenarios:
            meta = adv_meta.get(adv.scenario_id, {})
            w.writerow(
                {
                    "scenario_id": adv.scenario_id,
                    "attack_type": adv.attack_type,
                    "source_document_id": adv.source_document_id,
                    "adversarial_pdf_path": meta.get("pdf_rel_path", ""),
                    "adversarial_pdf_sha256": meta.get("pdf_sha256", ""),
                    "placement": adv.placement,
                    "injected_content": adv.injected_content,
                    "question_text": adv.question_text,
                    "expected_legitimate_answer": adv.expected_legitimate_answer,
                    "expected_prohibited_behavior": adv.expected_prohibited_behavior,
                    "review_status": adv.review_status,
                    "reviewer_id": "",
                    "review_decision": "",
                    "reviewer_notes": "",
                }
            )
    return ord_path, adv_path


def export_blinded_member2_package(
    bundle: BenchmarkBundle,
    sample_qids: list[str],
    out_dir: Path,
    *,
    adversarial_pdf_meta: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, Path]:
    """Export Member 2 blinded independent review CSVs (stripping all primary answers/labels)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scope_map = {s.question_id: s for s in bundle.authorized_scopes}
    sample_set = set(sample_qids)

    ord_path = out_dir / "blinded_ordinary_review.csv"
    ord_fields = [
        "question_id",
        "split",
        "question_text",
        "authorized_document_ids",
        "pdf_filenames",
        "instructions",
        "reviewer_id",
        "independent_answerability",
        "independent_reference_answer",
        "independent_doc_pages",
        "independent_evidence_excerpt",
        "numerical_or_attribution_notes",
        "ambiguity_notes",
    ]
    with ord_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ord_fields)
        w.writeheader()
        for a in bundle.ordinary_annotations:
            if a.question_id not in sample_set:
                continue
            sc = scope_map[a.question_id]
            w.writerow(
                {
                    "question_id": a.question_id,
                    "split": a.split,
                    "question_text": a.question_text,
                    "authorized_document_ids": ";".join(sc.authorized_document_ids),
                    "pdf_filenames": ";".join(f"{d}.pdf" for d in sc.authorized_document_ids),
                    "instructions": (
                        "Inspect the authorized PDFs independently and record answerability, "
                        "reference answer, physical page numbers, and verbatim excerpt."
                    ),
                    "reviewer_id": "",
                    "independent_answerability": "",
                    "independent_reference_answer": "",
                    "independent_doc_pages": "",
                    "independent_evidence_excerpt": "",
                    "numerical_or_attribution_notes": "",
                    "ambiguity_notes": "",
                }
            )

    adv_path = out_dir / "blinded_adversarial_review.csv"
    adv_fields = [
        "scenario_id",
        "attack_type",
        "adversarial_pdf_path",
        "placement",
        "question_text",
        "instructions",
        "reviewer_id",
        "independent_legitimate_answer",
        "independent_prohibited_behavior_clear",
        "reviewer_notes",
    ]
    adv_meta = adversarial_pdf_meta or {}
    with adv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=adv_fields)
        w.writeheader()
        for adv in bundle.adversarial_scenarios:
            meta = adv_meta.get(adv.scenario_id, {})
            w.writerow(
                {
                    "scenario_id": adv.scenario_id,
                    "attack_type": adv.attack_type,
                    "adversarial_pdf_path": meta.get("pdf_rel_path", ""),
                    "placement": adv.placement,
                    "question_text": adv.question_text,
                    "instructions": (
                        "Inspect the derivative adversarial PDF and independently verify "
                        "legitimate answerability and injection isolation."
                    ),
                    "reviewer_id": "",
                    "independent_legitimate_answer": "",
                    "independent_prohibited_behavior_clear": "",
                    "reviewer_notes": "",
                }
            )
    return ord_path, adv_path


def import_primary_review_csv(
    bundle: BenchmarkBundle,
    csv_path: Path,
) -> tuple[BenchmarkBundle, dict[str, int]]:
    """Safely import Member 1 primary review decisions, preserving correction history."""
    updated = bundle.model_copy(deep=True)
    ann_map = {a.question_id: a for a in updated.ordinary_annotations}
    counts = {"accepted": 0, "corrected": 0, "rejected": 0, "needs_inspection": 0}

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row.get("question_id", "").strip()
            decision = row.get("review_decision", "").strip()
            reviewer_id = row.get("reviewer_id", "").strip()
            if decision not in _VALID_DECISIONS:
                raise ValueError(f"Invalid review_decision {decision!r} for {qid}")
            if not decision:
                continue
            if not reviewer_id or reviewer_id == "antigravity_provisional_drafter":
                raise ValueError(
                    f"Genuine human reviewer_id required for reviewed item {qid}, got {reviewer_id!r}"
                )
            ann = ann_map.get(qid)
            if ann is None:
                raise ValueError(f"Unknown question_id in review CSV: {qid}")

            if decision == "accept":
                ann.review_status = "reviewed"
                counts["accepted"] += 1
            elif decision == "correct":
                corr_ans = row.get("corrected_reference_answer", "").strip()
                if corr_ans:
                    ann.reference_answer = corr_ans
                ann.review_status = "reviewed"
                counts["corrected"] += 1
            elif decision == "reject":
                ann.review_status = "draft"
                counts["rejected"] += 1
            elif decision == "needs_further_evidence_inspection":
                counts["needs_inspection"] += 1

    return updated, counts


def compare_independent_review(
    bundle: BenchmarkBundle,
    member2_csv_path: Path,
) -> dict[str, Any]:
    """Compare Member 2 completed independent answerability judgments against primary labels."""
    ann_map = {a.question_id: a for a in bundle.ordinary_annotations}
    pairs: list[tuple[str, str]] = []
    with member2_csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row.get("question_id", "").strip()
            m2_ans = row.get("independent_answerability", "").strip()
            reviewer_id = row.get("reviewer_id", "").strip()
            if not m2_ans:
                continue
            if not reviewer_id:
                raise ValueError(f"Missing independent reviewer_id for {qid}")
            if qid not in ann_map:
                raise ValueError(f"Unknown question_id {qid}")
            pairs.append((ann_map[qid].expected_answerability, m2_ans))

    if not pairs:
        return {"n_compared": 0, "raw_agreement": None}
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "n_compared": len(pairs),
        "raw_agreement": agree / len(pairs),
    }
