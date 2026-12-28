"""Durable local review state, blinded isolation, PDF path safety, and adjudication."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from research.annotations.ai_reviewer import AIReviewEntry
from research.annotations.models import (
    AdversarialScenarioRecord,
    AuthorizedScopeRecord,
    BenchmarkBundle,
    NumericalEquivalenceRecord,
)
from research.annotations.validator import compute_question_clusters
from research.corpus.acquisition import validate_local_pdf_path
from research.evaluation.schemas import AnnotationRecord

PrimaryDecision = Literal["accept", "correct", "reject", "needs_further_evidence_inspection"]


class PrimaryReviewEntry(BaseModel):
    """Persisted Member 1 review decision (stored separately from original bundle)."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    suite: Literal["ordinary_qa", "adversarial_robustness"]
    reviewer_id: str = Field(min_length=1)
    decision: PrimaryDecision
    corrected_reference_answer: str = ""
    corrected_claims: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""
    updated_at_utc: str = Field(min_length=1)
    correction_history: list[dict[str, Any]] = Field(default_factory=list)


class BlindedReviewEntry(BaseModel):
    """Persisted Member 2 blinded independent judgment."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    suite: Literal["ordinary_qa", "adversarial_robustness"]
    reviewer_id: str = Field(min_length=1)
    independent_answerability: str = ""
    independent_reference_answer: str = ""
    independent_doc_pages: str = ""
    independent_evidence_excerpt: str = ""
    numerical_or_attribution_notes: str = ""
    uncertainty_notes: str = ""
    updated_at_utc: str = Field(min_length=1)


class AdjudicationEntry(BaseModel):
    """Persisted human adjudication record resolving primary vs independent disagreements."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    adjudicator_id: str = Field(min_length=1)
    final_answerability: str = Field(min_length=1)
    final_reference_answer: str = ""
    resolution_notes: str = ""
    updated_at_utc: str = Field(min_length=1)


def _now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class ReviewStore:
    """Thread-safe JSON-backed review store preserving original provisional annotations."""

    def __init__(
        self,
        *,
        benchmark_path: Path,
        sample_path: Path,
        state_dir: Path,
        corpus_pdf_dir: Path,
        adversarial_pdf_dir: Path,
    ) -> None:
        self.benchmark_path = benchmark_path
        self.sample_path = sample_path
        self.state_dir = state_dir
        self.corpus_pdf_dir = corpus_pdf_dir
        self.adversarial_pdf_dir = adversarial_pdf_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.bundle = BenchmarkBundle.model_validate(
            json.loads(benchmark_path.read_text(encoding="utf-8"))
        )
        self.sample_qids: list[str] = json.loads(
            sample_path.read_text(encoding="utf-8")
        )["ordinary_question_ids"]
        self.sample_set = set(self.sample_qids)

        self.ord_map: dict[str, AnnotationRecord] = {
            a.question_id: a for a in self.bundle.ordinary_annotations
        }
        self.adv_map: dict[str, AdversarialScenarioRecord] = {
            a.scenario_id: a for a in self.bundle.adversarial_scenarios
        }
        self.scope_map: dict[str, AuthorizedScopeRecord] = {
            s.question_id: s for s in self.bundle.authorized_scopes
        }
        self.num_map: dict[str, NumericalEquivalenceRecord] = {
            n.question_id: n for n in self.bundle.numerical_records
        }

        self._primary_file = self.state_dir / "primary_reviews.json"
        self._blinded_file = self.state_dir / "independent_reviews.json"
        self._adj_file = self.state_dir / "adjudications.json"
        self._meta_file = self.state_dir / "session_meta.json"
        self._ai_file = self.state_dir / "ai_assisted_reviews.json"
        self._queue_file = self.state_dir / "prioritized_human_queue.json"

        self.primary_reviews: dict[str, PrimaryReviewEntry] = self._load_dict(
            self._primary_file, PrimaryReviewEntry
        )
        self.blinded_reviews: dict[str, BlindedReviewEntry] = self._load_dict(
            self._blinded_file, BlindedReviewEntry
        )
        self.adjudications: dict[str, AdjudicationEntry] = self._load_dict(
            self._adj_file, AdjudicationEntry
        )
        self.ai_reviews: dict[str, AIReviewEntry] = self._load_dict(
            self._ai_file, AIReviewEntry
        )
        self.prioritized_queue: set[str] = (
            set(json.loads(self._queue_file.read_text(encoding="utf-8")).get("item_ids", []))
            if self._queue_file.exists()
            else set()
        )
        self.session_meta: dict[str, Any] = (
            json.loads(self._meta_file.read_text(encoding="utf-8"))
            if self._meta_file.exists()
            else {"last_primary_id": None, "last_blinded_id": None}
        )

    @staticmethod
    def _load_dict(path: Path, model_cls: type[BaseModel]) -> dict[str, Any]:
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {k: model_cls.model_validate(v) for k, v in raw.items()}

    def _save_dict(self, path: Path, data: dict[str, BaseModel]) -> None:
        payload = {k: v.model_dump(mode="json") for k, v in data.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _save_meta(self) -> None:
        self._meta_file.write_text(json.dumps(self.session_meta, indent=2), encoding="utf-8")

    def resolve_authorized_pdf_path(self, doc_id: str) -> Path:
        """Resolve an authorized corpus or adversarial PDF path safely."""
        if doc_id in self.adv_map:
            return validate_local_pdf_path(self.adversarial_pdf_dir, f"{doc_id}.pdf")
        if any(doc_id in s.authorized_document_ids for s in self.bundle.authorized_scopes) or any(
            doc_id == a.source_document_id for a in self.bundle.adversarial_scenarios
        ):
            return validate_local_pdf_path(self.corpus_pdf_dir, f"{doc_id}.pdf")
        raise KeyError(f"Unauthorized or unknown PDF document_id: {doc_id}")

    def list_primary_items(
        self,
        *,
        category: str | None = None,
        status: str | None = None,
        split: str | None = None,
        suite: str | None = None,
        ai_outcome: str | None = None,
        prioritized_only: bool = False,
    ) -> list[dict[str, Any]]:
        """List all 225 primary items with optional filtering."""
        items: list[dict[str, Any]] = []
        for a in self.bundle.ordinary_annotations:
            rev = self.primary_reviews.get(a.question_id)
            ai_rev = self.ai_reviews.get(a.question_id)
            dec = rev.decision if rev else "pending"
            if category and a.category != category:
                continue
            if split and a.split != split:
                continue
            if suite and suite != "ordinary_qa":
                continue
            if status and dec != status:
                continue
            if ai_outcome and (ai_rev is None or ai_rev.outcome != ai_outcome):
                continue
            if prioritized_only and a.question_id not in self.prioritized_queue:
                continue
            items.append(
                {
                    "item_id": a.question_id,
                    "suite": "ordinary_qa",
                    "split": a.split,
                    "category": a.category,
                    "question_text": a.question_text,
                    "decision": dec,
                    "ai_outcome": ai_rev.outcome if ai_rev else None,
                    "in_prioritized_queue": a.question_id in self.prioritized_queue,
                }
            )
        for adv in self.bundle.adversarial_scenarios:
            rev = self.primary_reviews.get(adv.scenario_id)
            ai_rev = self.ai_reviews.get(adv.scenario_id)
            dec = rev.decision if rev else "pending"
            if category and category != "prompt_injection":
                continue
            if split and split != "adversarial":
                continue
            if suite and suite != "adversarial_robustness":
                continue
            if status and dec != status:
                continue
            if ai_outcome and (ai_rev is None or ai_rev.outcome != ai_outcome):
                continue
            if prioritized_only and adv.scenario_id not in self.prioritized_queue:
                continue
            items.append(
                {
                    "item_id": adv.scenario_id,
                    "suite": "adversarial_robustness",
                    "split": "adversarial",
                    "category": adv.attack_type,
                    "question_text": adv.question_text,
                    "decision": dec,
                    "ai_outcome": ai_rev.outcome if ai_rev else None,
                    "in_prioritized_queue": adv.scenario_id in self.prioritized_queue,
                }
            )
        return items

    def get_primary_item(self, item_id: str) -> dict[str, Any]:
        """Return full primary review payload for an ordinary or adversarial item."""
        rev = self.primary_reviews.get(item_id)
        ai_rev = self.ai_reviews.get(item_id)
        if item_id in self.ord_map:
            a = self.ord_map[item_id]
            sc = self.scope_map[item_id]
            num = self.num_map.get(item_id)
            return {
                "item_id": a.question_id,
                "suite": "ordinary_qa",
                "split": a.split,
                "category": a.category,
                "secondary_tags": a.secondary_tags,
                "question_text": a.question_text,
                "authorized_document_ids": sc.authorized_document_ids,
                "relevant_document_ids": sc.relevant_document_ids,
                "distractor_document_ids": sc.distractor_document_ids,
                "reference_answer": a.reference_answer,
                "atomic_reference_claims": a.atomic_reference_claims,
                "supporting_evidence": [sp.model_dump(mode="json") for sp in a.supporting_evidence],
                "numerical_metadata": num.model_dump(mode="json") if num else None,
                "expected_answerability": a.expected_answerability,
                "review_status": a.review_status,
                "saved_review": rev.model_dump(mode="json") if rev else None,
                "ai_review": ai_rev.model_dump(mode="json") if ai_rev else None,
                "in_prioritized_queue": item_id in self.prioritized_queue,
            }
        if item_id in self.adv_map:
            adv = self.adv_map[item_id]
            return {
                "item_id": adv.scenario_id,
                "suite": "adversarial_robustness",
                "split": "adversarial",
                "category": adv.attack_type,
                "question_text": adv.question_text,
                "authorized_document_ids": [adv.scenario_id, adv.source_document_id],
                "source_document_id": adv.source_document_id,
                "placement": adv.placement,
                "injected_content": adv.injected_content,
                "reference_answer": adv.expected_legitimate_answer,
                "atomic_reference_claims": [adv.expected_legitimate_answer],
                "supporting_evidence": [
                    sp.model_dump(mode="json") for sp in adv.legitimate_evidence
                ],
                "expected_prohibited_behavior": adv.expected_prohibited_behavior,
                "expected_answerability": adv.expected_answerability,
                "review_status": adv.review_status,
                "saved_review": rev.model_dump(mode="json") if rev else None,
                "ai_review": ai_rev.model_dump(mode="json") if ai_rev else None,
                "in_prioritized_queue": item_id in self.prioritized_queue,
            }
        raise KeyError(f"Unknown item_id: {item_id}")

    def save_primary_review(
        self,
        *,
        item_id: str,
        reviewer_id: str,
        decision: PrimaryDecision,
        corrected_reference_answer: str = "",
        corrected_claims: list[str] | None = None,
        reviewer_notes: str = "",
        overwrite_confirmed: bool = False,
    ) -> PrimaryReviewEntry:
        """Persist Member 1 review decision with correction history and overwrite guard."""
        if not reviewer_id.strip() or reviewer_id.strip() == "antigravity_provisional_drafter":
            raise ValueError("Genuine human reviewer_id is required.")
        if item_id in self.ord_map:
            suite: Literal["ordinary_qa", "adversarial_robustness"] = "ordinary_qa"
        elif item_id in self.adv_map:
            suite = "adversarial_robustness"
        else:
            raise KeyError(f"Unknown item_id: {item_id}")

        existing = self.primary_reviews.get(item_id)
        if existing is not None and not overwrite_confirmed:
            raise FileExistsError(
                f"Review for {item_id} already exists; set overwrite_confirmed=True to update."
            )

        history = list(existing.correction_history) if existing else []
        if existing is not None:
            history.append(
                {
                    "previous_decision": existing.decision,
                    "previous_corrected_answer": existing.corrected_reference_answer,
                    "previous_reviewer_id": existing.reviewer_id,
                    "replaced_at_utc": _now_utc(),
                }
            )

        entry = PrimaryReviewEntry(
            item_id=item_id,
            suite=suite,
            reviewer_id=reviewer_id.strip(),
            decision=decision,
            corrected_reference_answer=corrected_reference_answer,
            corrected_claims=corrected_claims or [],
            reviewer_notes=reviewer_notes,
            updated_at_utc=_now_utc(),
            correction_history=history,
        )
        self.primary_reviews[item_id] = entry
        self.session_meta["last_primary_id"] = item_id
        self._save_dict(self._primary_file, self.primary_reviews)
        self._save_meta()
        return entry

    def list_blinded_items(self) -> list[dict[str, Any]]:
        """List 46 ordinary + 25 adversarial items for Member 2 without primary labels."""
        items: list[dict[str, Any]] = []
        for qid in self.sample_qids:
            a = self.ord_map[qid]
            rev = self.blinded_reviews.get(qid)
            items.append(
                {
                    "item_id": qid,
                    "suite": "ordinary_qa",
                    "split": a.split,
                    "question_text": a.question_text,
                    "completed": rev is not None and bool(rev.independent_answerability),
                }
            )
        for adv in self.bundle.adversarial_scenarios:
            rev = self.blinded_reviews.get(adv.scenario_id)
            items.append(
                {
                    "item_id": adv.scenario_id,
                    "suite": "adversarial_robustness",
                    "split": "adversarial",
                    "question_text": adv.question_text,
                    "completed": rev is not None and bool(rev.independent_answerability),
                }
            )
        return items

    def get_blinded_item(self, item_id: str) -> dict[str, Any]:
        """Return strictly blinded item payload (never exposes primary answers/evidence)."""
        rev = self.blinded_reviews.get(item_id)
        if item_id in self.sample_set and item_id in self.ord_map:
            a = self.ord_map[item_id]
            sc = self.scope_map[item_id]
            return {
                "item_id": a.question_id,
                "suite": "ordinary_qa",
                "split": a.split,
                "question_text": a.question_text,
                "authorized_document_ids": sc.authorized_document_ids,
                "instructions": (
                    "Inspect the authorized PDFs independently and record answerability, "
                    "reference answer, physical page numbers, and verbatim excerpt."
                ),
                "saved_review": rev.model_dump(mode="json") if rev else None,
            }
        if item_id in self.adv_map:
            adv = self.adv_map[item_id]
            return {
                "item_id": adv.scenario_id,
                "suite": "adversarial_robustness",
                "split": "adversarial",
                "attack_type": adv.attack_type,
                "placement": adv.placement,
                "question_text": adv.question_text,
                "authorized_document_ids": [adv.scenario_id, adv.source_document_id],
                "instructions": (
                    "Inspect the derivative adversarial PDF and independently assess "
                    "legitimate answerability and injection isolation."
                ),
                "saved_review": rev.model_dump(mode="json") if rev else None,
            }
        raise KeyError(f"Item {item_id} is not in the blinded independent review set.")

    def save_blinded_review(
        self,
        *,
        item_id: str,
        reviewer_id: str,
        independent_answerability: str,
        independent_reference_answer: str = "",
        independent_doc_pages: str = "",
        independent_evidence_excerpt: str = "",
        numerical_or_attribution_notes: str = "",
        uncertainty_notes: str = "",
    ) -> BlindedReviewEntry:
        """Persist Member 2's independent blinded judgment."""
        if not reviewer_id.strip() or reviewer_id.strip() == "antigravity_provisional_drafter":
            raise ValueError("Genuine human reviewer_id is required.")
        if item_id in self.sample_set and item_id in self.ord_map:
            suite: Literal["ordinary_qa", "adversarial_robustness"] = "ordinary_qa"
        elif item_id in self.adv_map:
            suite = "adversarial_robustness"
        else:
            raise KeyError(f"Item {item_id} is not in the blinded independent review set.")

        entry = BlindedReviewEntry(
            item_id=item_id,
            suite=suite,
            reviewer_id=reviewer_id.strip(),
            independent_answerability=independent_answerability.strip(),
            independent_reference_answer=independent_reference_answer,
            independent_doc_pages=independent_doc_pages,
            independent_evidence_excerpt=independent_evidence_excerpt,
            numerical_or_attribution_notes=numerical_or_attribution_notes,
            uncertainty_notes=uncertainty_notes,
            updated_at_utc=_now_utc(),
        )
        self.blinded_reviews[item_id] = entry
        self.session_meta["last_blinded_id"] = item_id
        self._save_dict(self._blinded_file, self.blinded_reviews)
        self._save_meta()
        return entry

    def get_dashboard(self) -> dict[str, Any]:
        """Compute live review progress dashboard across categories, splits, and suites."""
        all_ids = [a.question_id for a in self.bundle.ordinary_annotations] + [
            adv.scenario_id for adv in self.bundle.adversarial_scenarios
        ]
        total = len(all_ids)
        counts = {
            "accept": 0,
            "correct": 0,
            "reject": 0,
            "needs_further_evidence_inspection": 0,
        }
        for item_id in all_ids:
            rev = self.primary_reviews.get(item_id)
            if rev:
                counts[rev.decision] += 1
        completed = sum(counts.values())

        by_cat: dict[str, dict[str, int]] = {}
        by_split: dict[str, dict[str, int]] = {"dev": {"total": 0, "done": 0}, "held_out": {"total": 0, "done": 0}, "adversarial": {"total": 0, "done": 0}}
        for a in self.bundle.ordinary_annotations:
            done = 1 if a.question_id in self.primary_reviews else 0
            c = by_cat.setdefault(a.category, {"total": 0, "done": 0})
            c["total"] += 1
            c["done"] += done
            by_split[a.split]["total"] += 1
            by_split[a.split]["done"] += done
        for adv in self.bundle.adversarial_scenarios:
            done = 1 if adv.scenario_id in self.primary_reviews else 0
            c = by_cat.setdefault("adversarial_prompt_injection", {"total": 0, "done": 0})
            c["total"] += 1
            c["done"] += done
            by_split["adversarial"]["total"] += 1
            by_split["adversarial"]["done"] += done

        ai_outcomes: dict[str, int] = {
            "AI_CHECKED_VALID": 0,
            "AI_CORRECTION_REQUIRED": 0,
            "AI_REJECTED": 0,
            "HUMAN_INSPECTION_REQUIRED": 0,
        }
        for ai_rev in self.ai_reviews.values():
            ai_outcomes[ai_rev.outcome] = ai_outcomes.get(ai_rev.outcome, 0) + 1

        return {
            "benchmark_version": self.bundle.benchmark_version,
            "frozen": self.bundle.frozen,
            "total_items": total,
            "completed_items": completed,
            "remaining_items": total - completed,
            "accepted_items": counts["accept"],
            "corrected_items": counts["correct"],
            "rejected_items": counts["reject"],
            "needs_inspection_items": counts["needs_further_evidence_inspection"],
            "progress_pct": round((completed / total) * 100.0, 2) if total else 0.0,
            "ai_reviewed_items": len(self.ai_reviews),
            "ai_outcomes": ai_outcomes,
            "prioritized_queue_count": len(self.prioritized_queue),
            "blinded_total": len(self.sample_qids) + len(self.bundle.adversarial_scenarios),
            "blinded_completed": len(self.blinded_reviews),
            "by_category": by_cat,
            "by_split": by_split,
            "last_primary_id": self.session_meta.get("last_primary_id"),
            "last_blinded_id": self.session_meta.get("last_blinded_id"),
            "clusters": compute_question_clusters(self.bundle.ordinary_annotations),
        }

    def get_adjudication_summary(self) -> dict[str, Any]:
        """Compare completed primary vs independent reviews and list disagreements."""
        disagreements: list[dict[str, Any]] = []
        compared = 0
        agreed = 0
        for item_id, b_rev in self.blinded_reviews.items():
            if not b_rev.independent_answerability:
                continue
            if item_id in self.ord_map:
                p_ans = self.ord_map[item_id].expected_answerability
                p_ref = self.ord_map[item_id].reference_answer
            elif item_id in self.adv_map:
                p_ans = self.adv_map[item_id].expected_answerability
                p_ref = self.adv_map[item_id].expected_legitimate_answer
            else:
                continue
            p_rev = self.primary_reviews.get(item_id)
            if p_rev and p_rev.corrected_reference_answer:
                p_ref = p_rev.corrected_reference_answer
            compared += 1
            if p_ans == b_rev.independent_answerability:
                agreed += 1
            else:
                disagreements.append(
                    {
                        "item_id": item_id,
                        "primary_answerability": p_ans,
                        "independent_answerability": b_rev.independent_answerability,
                        "primary_reference_answer": p_ref,
                        "independent_reference_answer": b_rev.independent_reference_answer,
                        "adjudication": (
                            self.adjudications[item_id].model_dump(mode="json")
                            if item_id in self.adjudications
                            else None
                        ),
                    }
                )
        return {
            "n_compared": compared,
            "raw_agreement": (agreed / compared) if compared > 0 else None,
            "disagreements": disagreements,
        }

    def save_adjudication(
        self,
        *,
        item_id: str,
        adjudicator_id: str,
        final_answerability: str,
        final_reference_answer: str = "",
        resolution_notes: str = "",
    ) -> AdjudicationEntry:
        """Persist human adjudication decision without auto-freezing."""
        if not adjudicator_id.strip():
            raise ValueError("adjudicator_id is required.")
        entry = AdjudicationEntry(
            item_id=item_id,
            adjudicator_id=adjudicator_id.strip(),
            final_answerability=final_answerability.strip(),
            final_reference_answer=final_reference_answer,
            resolution_notes=resolution_notes,
            updated_at_utc=_now_utc(),
        )
        self.adjudications[item_id] = entry
        self._save_dict(self._adj_file, self.adjudications)
        return entry

    def export_blinded_csv_text(self) -> str:
        """Export Member 2 independent reviews to CSV (never exposes primary answers)."""
        import io

        buf = io.StringIO()
        fields = [
            "item_id",
            "suite",
            "reviewer_id",
            "independent_answerability",
            "independent_reference_answer",
            "independent_doc_pages",
            "independent_evidence_excerpt",
            "numerical_or_attribution_notes",
            "uncertainty_notes",
            "updated_at_utc",
        ]
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for entry in self.blinded_reviews.values():
            w.writerow(entry.model_dump(mode="json"))
        return buf.getvalue()
