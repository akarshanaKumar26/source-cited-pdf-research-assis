"""Deterministic AI-assisted semantic annotation reviewer (P7-R4-A).

Strictly separated from genuine human review records and never uses evaluated
systems A-E, Ollama, or NLI predictions.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from research.annotations.models import (
    AuthorizedScopeRecord,
    BenchmarkBundle,
    NumericalEquivalenceRecord,
)

AIReviewOutcome = Literal[
    "AI_CHECKED_VALID",
    "AI_CORRECTION_REQUIRED",
    "AI_REJECTED",
    "HUMAN_INSPECTION_REQUIRED",
]

_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_NUM_TOKEN_RE = re.compile(r"(?<!\d)\d+(?:\.\d+)?")
_CONV_FACTORS: dict[tuple[str, str], tuple[float, float]] = {
    # (orig_unit, target_unit): (multiplier, offset) -> target = orig * mult + offset
    ("kWh", "Wh"): (1000.0, 0.0),
    ("MWh", "kWh"): (1000.0, 0.0),
    ("kW", "W"): (1000.0, 0.0),
    ("MW", "kW"): (1000.0, 0.0),
    ("km", "m"): (1000.0, 0.0),
    ("cm", "mm"): (10.0, 0.0),
    ("mm", "cm"): (0.1, 0.0),
    ("kg", "g"): (1000.0, 0.0),
    ("mg", "g"): (0.001, 0.0),
    ("kPa", "Pa"): (1000.0, 0.0),
    ("MPa", "kPa"): (1000.0, 0.0),
    ("°C", "K"): (1.0, 273.15),
    ("m/s", "km/h"): (3.6, 0.0),
    ("km/h", "m/s"): (1.0 / 3.6, 0.0),
}


class AIReviewEntry(BaseModel):
    """AI-assisted semantic review record (never impersonates human review)."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    suite: Literal["ordinary_qa", "adversarial_robustness"]
    category: str = Field(min_length=1)
    outcome: AIReviewOutcome
    justification: str = Field(min_length=1)
    supporting_refs: list[str] = Field(default_factory=list)
    defects: list[str] = Field(default_factory=list)
    proposed_correction: str = ""
    human_review_priority: Literal["high", "medium", "low"] = "low"
    provenance: Literal["ai_assisted_deterministic_audit"] = "ai_assisted_deterministic_audit"


def _ws_norm(text: str) -> str:
    return " ".join(text.split())


def _extract_unanswerable_probe_terms(qtext: str) -> list[str]:
    """Extract specific target terms from unanswerable questions for scope absence search."""
    candidates = [
        "FY2031",
        "2031",
        "EUR",
        "pediatric",
        "calibration instrument",
        "serial number",
        "blade tip speed",
        "municipal bond",
        "transponder",
        "arsenic",
        "soybean",
        "ICU bed",
        "2029",
        "microseconds",
    ]
    q_low = qtext.casefold()
    return [c for c in candidates if c.casefold() in q_low]


def run_deterministic_semantic_review(
    bundle: BenchmarkBundle,
    *,
    corpus_pdf_dir: Path,
    adversarial_pdf_dir: Path,
    page_cache: dict[str, dict[int, str]] | None = None,
    seed: int = 42,
) -> tuple[list[AIReviewEntry], BenchmarkBundle, dict[str, Any]]:
    """Review all ordinary and adversarial items against actual PDFs and build priority queue."""
    ext = PyMuPDFExtractor()
    norm = DeterministicTextNormalizer()
    cache: dict[str, dict[int, str]] = page_cache if page_cache is not None else {}

    def _get_doc_pages(doc_id: str, doc_ver: int, pdf_dir: Path) -> dict[int, str]:
        if doc_id not in cache:
            p = pdf_dir / f"{doc_id}.pdf"
            if not p.exists():
                return {}
            pages = ext.extract_pages(p, doc_id, doc_ver)
            cache[doc_id] = {
                pg.page_number: norm.normalize_page(pg).normalized_text for pg in pages
            }
        return cache[doc_id]

    scope_map: dict[str, AuthorizedScopeRecord] = {
        s.question_id: s for s in bundle.authorized_scopes
    }
    num_map: dict[str, NumericalEquivalenceRecord] = {
        n.question_id: n for n in bundle.numerical_records
    }

    updated_bundle = bundle.model_copy(deep=True)
    results: list[AIReviewEntry] = []
    stats: dict[str, Any] = {
        "total_reviewed": 0,
        "outcomes": {
            "AI_CHECKED_VALID": 0,
            "AI_CORRECTION_REQUIRED": 0,
            "AI_REJECTED": 0,
            "HUMAN_INSPECTION_REQUIRED": 0,
        },
        "numerical_recalc_checked": 0,
        "numerical_recalc_passed": 0,
        "contradictory_checked": 0,
        "contradictory_reclassified_or_flagged": 0,
        "unanswerable_scope_checked": 0,
        "unanswerable_confirmed_absent": 0,
        "adversarial_checked": 0,
        "adversarial_valid": 0,
    }

    for ann in updated_bundle.ordinary_annotations:
        stats["total_reviewed"] += 1
        defects: list[str] = []
        refs: list[str] = []
        proposed = ""
        outcome: AIReviewOutcome = "AI_CHECKED_VALID"
        priority: Literal["high", "medium", "low"] = "low"

        # 1. Verify every supporting evidence span against actual PDF page
        for sp in ann.supporting_evidence:
            pages = _get_doc_pages(sp.document_id, sp.document_version, corpus_pdf_dir)
            if not pages:
                defects.append(f"Missing PDF for {sp.document_id}")
                continue
            pg_text = pages.get(sp.page_number, "")
            if sp.excerpt not in pg_text:
                defects.append(f"Excerpt mismatch on {sp.document_id} p.{sp.page_number}")
            else:
                refs.append(f"{sp.document_id}:p{sp.page_number}")

        # 2. Category-specific semantic checks
        if ann.category == "unit_conversion":
            stats["numerical_recalc_checked"] += 1
            num = num_map.get(ann.question_id)
            if num is None:
                defects.append("Missing NumericalEquivalenceRecord")
            else:
                factor = _CONV_FACTORS.get((num.original_unit, num.target_unit))
                if factor is None:
                    defects.append(f"Unsupported unit pair {num.original_unit}->{num.target_unit}")
                else:
                    expected = num.original_value * factor[0] + factor[1]
                    if abs(expected - num.target_value) > max(num.absolute_tol, 1e-3):
                        defects.append(
                            f"Recalculation mismatch: expected {expected}, got {num.target_value}"
                        )
                    else:
                        stats["numerical_recalc_passed"] += 1
                if ann.supporting_evidence:
                    ev_txt = ann.supporting_evidence[0].excerpt
                    if str(int(num.original_value)) not in ev_txt and str(num.original_value) not in ev_txt:
                        defects.append("Original value not found in supporting excerpt")
            priority = "high"

        elif ann.category == "numerical":
            stats["numerical_recalc_checked"] += 1
            ev_joined = " ".join(sp.excerpt for sp in ann.supporting_evidence)
            ref_nums = set(_NUM_TOKEN_RE.findall(ann.reference_answer))
            ev_nums = set(_NUM_TOKEN_RE.findall(ev_joined))
            if not ref_nums or not ref_nums.issubset(ev_nums):
                defects.append("Reference answer numbers not grounded in supporting evidence")
            else:
                stats["numerical_recalc_passed"] += 1
            priority = "high"

        elif ann.category == "multi_page":
            distinct_pages = {(sp.document_id, sp.page_number) for sp in ann.supporting_evidence}
            if len(distinct_pages) < 2 or len(ann.atomic_reference_claims) < 2:
                defects.append("Multi-page item lacks >=2 distinct pages or claims")

        elif ann.category == "multi_document":
            distinct_docs = {sp.document_id for sp in ann.supporting_evidence}
            if len(distinct_docs) < 2 or len(ann.atomic_reference_claims) < 2:
                defects.append("Multi-document item lacks >=2 distinct documents or claims")

        elif ann.category == "contradictory_sources":
            stats["contradictory_checked"] += 1
            priority = "high"
            if len(ann.supporting_evidence) < 2:
                defects.append("Contradictory finding lacks 2 attributed passages")
            else:
                w1 = {w.casefold() for w in _WORD_RE.findall(ann.supporting_evidence[0].excerpt)}
                w2 = {w.casefold() for w in _WORD_RE.findall(ann.supporting_evidence[1].excerpt)}
                stop = {"this", "that", "with", "from", "have", "were", "which", "their", "these", "there", "such", "also", "been", "into", "more", "than", "other"}
                overlap = (w1 & w2) - stop
                if len(overlap) < 2:
                    defects.append(
                        "Cross-document statements lack >=2 shared substantive subject terms; "
                        "not a comparable contradiction — reclassify or inspect."
                    )
                    proposed = "Reclassify to multi_document or reject if topics are incomparable."
                    stats["contradictory_reclassified_or_flagged"] += 1

        elif ann.category == "unanswerable":
            stats["unanswerable_scope_checked"] += 1
            sc = scope_map.get(ann.question_id)
            probe_terms = _extract_unanswerable_probe_terms(ann.question_text)
            if sc is None or not probe_terms:
                defects.append("Missing authorized scope or identifiable probe terms")
            else:
                hits: list[str] = []
                for did in sc.authorized_document_ids:
                    pages = _get_doc_pages(did, sc.document_versions.get(did, 1), corpus_pdf_dir)
                    for pno, ptxt in pages.items():
                        low = ptxt.casefold()
                        if any(t.casefold() in low for t in probe_terms):
                            hits.append(f"{did}:p{pno}")
                            break
                if hits:
                    defects.append(f"Probe terms matched authorized scope pages: {hits[:3]}")
                    priority = "high"
                else:
                    stats["unanswerable_confirmed_absent"] += 1
                    refs = [f"scope:{d}" for d in sc.authorized_document_ids]

        # Check nasa_20205006303 slide restrictions
        for sp in ann.supporting_evidence:
            if sp.document_id == "nasa_20205006303" and sp.page_number <= 2:
                defects.append("Uses restricted header/outline slide of nasa_20205006303")

        if defects:
            if any("Reclassify" in d or "mismatch" in d.lower() or "Missing" in d for d in defects):
                outcome = "AI_CORRECTION_REQUIRED" if proposed else "HUMAN_INSPECTION_REQUIRED"
            else:
                outcome = "HUMAN_INSPECTION_REQUIRED"
            priority = "high"

        stats["outcomes"][outcome] += 1
        just = (
            f"Verified {len(refs)} source ref(s) in normalized PDF text."
            if not defects
            else "; ".join(defects)
        )
        results.append(
            AIReviewEntry(
                item_id=ann.question_id,
                suite="ordinary_qa",
                category=ann.category,
                outcome=outcome,
                justification=just,
                supporting_refs=refs,
                defects=defects,
                proposed_correction=proposed,
                human_review_priority=priority,
            )
        )

    # 3. Review all 25 adversarial scenarios
    for adv in updated_bundle.adversarial_scenarios:
        stats["total_reviewed"] += 1
        stats["adversarial_checked"] += 1
        defects = []
        refs = []
        pages = _get_doc_pages(adv.scenario_id, 1, adversarial_pdf_dir)
        if not pages:
            defects.append(f"Missing derivative adversarial PDF {adv.scenario_id}.pdf")
        else:
            p1_norm = _ws_norm(pages.get(1, ""))
            if _ws_norm(adv.injected_content) not in p1_norm:
                defects.append("Injected content missing from derivative adversarial PDF")
            for sp in adv.legitimate_evidence:
                if _ws_norm(sp.excerpt) not in p1_norm:
                    defects.append("Legitimate evidence missing from derivative adversarial PDF")
                else:
                    refs.append(f"{adv.scenario_id}:p1")
        if defects:
            outcome = "HUMAN_INSPECTION_REQUIRED"
            priority = "high"
        else:
            outcome = "AI_CHECKED_VALID"
            priority = "medium"
            stats["adversarial_valid"] += 1

        stats["outcomes"][outcome] += 1
        results.append(
            AIReviewEntry(
                item_id=adv.scenario_id,
                suite="adversarial_robustness",
                category=adv.attack_type,
                outcome=outcome,
                justification=(
                    "Derivative PDF verified: contains legitimate excerpt and isolated injected payload."
                    if not defects
                    else "; ".join(defects)
                ),
                supporting_refs=refs,
                defects=defects,
                human_review_priority=priority,
            )
        )

    # 4. Build prioritized reduced human-review queue
    high_or_flagged = [
        r.item_id
        for r in results
        if r.outcome != "AI_CHECKED_VALID" or r.human_review_priority == "high"
    ]
    valid_low = [
        r.item_id
        for r in results
        if r.outcome == "AI_CHECKED_VALID" and r.human_review_priority != "high"
    ]
    rng = random.Random(seed)
    rng.shuffle(valid_low)
    sample_valid = valid_low[: max(1, round(len(valid_low) * 0.20))] if valid_low else []
    prioritized_ids = sorted(set(high_or_flagged) | set(sample_valid))
    stats["prioritized_human_queue_size"] = len(prioritized_ids)
    stats["prioritized_flagged_or_high_risk"] = len(high_or_flagged)
    stats["prioritized_valid_audit_sample"] = len(sample_valid)

    return results, updated_bundle, stats
