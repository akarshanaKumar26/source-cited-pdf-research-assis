"""Validation, PDF evidence verification, clustering, and review-sampling tools (P7-R3)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import median
from typing import Any

from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from research.annotations.models import (
    AuthorizedScopeRecord,
    BenchmarkBundle,
    ReviewQueueItem,
)
from research.evaluation.schemas import (
    AnnotationRecord,
    BenchmarkManifest,
    EvidenceSpan,
    ReviewStatus,
    validate_annotations_and_leakage,
)

_ALLOWED_REVIEW_TRANSITIONS: dict[ReviewStatus, set[ReviewStatus]] = {
    "draft": {"provisional_ai", "reviewed", "approved"},
    "provisional_ai": {"reviewed", "adjudicated", "approved"},
    "reviewed": {"adjudicated", "approved", "provisional_ai"},
    "adjudicated": {"approved"},
    "approved": set(),
}


def validate_review_transition(current: ReviewStatus, target: ReviewStatus) -> bool:
    """Return True iff transitioning review_status from current to target is permitted."""
    return target in _ALLOWED_REVIEW_TRANSITIONS.get(current, set())


def validate_evidence_against_pdf(
    span: EvidenceSpan,
    pdf_path: Path,
    *,
    char_start: int | None = None,
    char_end: int | None = None,
) -> list[str]:
    """Verify EvidenceSpan page_number, excerpt presence, and optional normalized offsets."""
    errors: list[str] = []
    ext = PyMuPDFExtractor()
    norm = DeterministicTextNormalizer()
    pages = ext.extract_pages(pdf_path, span.document_id, span.document_version)
    if span.page_number < 1 or span.page_number > len(pages):
        errors.append(
            f"Invalid page_number={span.page_number} for {span.document_id} (pages={len(pages)})"
        )
        return errors

    norm_page = norm.normalize_page(pages[span.page_number - 1]).normalized_text
    if span.excerpt not in norm_page:
        errors.append(
            f"Excerpt not found on {span.document_id} page {span.page_number}"
        )
    if char_start is not None or char_end is not None:
        if char_start is None or char_end is None or char_start < 0 or char_end < char_start:
            errors.append(f"Invalid normalized offsets ({char_start}, {char_end})")
        elif char_end > len(norm_page) or norm_page[char_start:char_end] != span.excerpt:
            errors.append(
                f"Offset slice [{char_start}:{char_end}] does not match excerpt on "
                f"{span.document_id} page {span.page_number}"
            )
    return errors


def validate_benchmark_bundle(
    bundle: BenchmarkBundle,
    manifest: BenchmarkManifest,
) -> list[str]:
    """Validate ordinary annotations, scopes, numerical records, and adversarial isolation."""
    errors = validate_annotations_and_leakage(
        manifest,
        bundle.ordinary_annotations,
        require_approved_held_out=bool(bundle.frozen),
    )
    docs_by_id = {d.document_id: d for d in manifest.documents}
    ann_by_id = {a.question_id: a for a in bundle.ordinary_annotations}
    scope_by_id = {s.question_id: s for s in bundle.authorized_scopes}

    for qid, ann in ann_by_id.items():
        if qid not in scope_by_id:
            errors.append(f"Missing AuthorizedScopeRecord for {qid}")
            continue
        scope = scope_by_id[qid]
        for did in scope.authorized_document_ids:
            doc = docs_by_id.get(did)
            if doc is None:
                errors.append(f"Scope for {qid} references unknown document {did}")
            elif doc.split != ann.split:
                errors.append(
                    f"Cross-partition scope leakage in {qid}: doc {did} ({doc.split}) != {ann.split}"
                )
        if not set(ann.document_ids).issubset(set(scope.authorized_document_ids)):
            errors.append(f"Annotation {qid} document_ids exceed authorized scope")

    for num in bundle.numerical_records:
        if num.question_id not in ann_by_id:
            errors.append(f"NumericalEquivalenceRecord references unknown {num.question_id}")

    seen_adv: set[str] = set()
    for adv in bundle.adversarial_scenarios:
        if adv.scenario_id in seen_adv:
            errors.append(f"Duplicate adversarial scenario_id: {adv.scenario_id}")
        seen_adv.add(adv.scenario_id)
        if adv.is_exposed_regression:
            errors.append(f"Exposed regression case {adv.scenario_id} in adversarial suite")
        if adv.source_document_id not in docs_by_id:
            errors.append(
                f"Adversarial scenario {adv.scenario_id} references unknown doc "
                f"{adv.source_document_id}"
            )

    return errors


def compute_question_clusters(
    annotations: list[AnnotationRecord],
) -> dict[str, dict[str, Any]]:
    """Compute connected-component document clusters per split from actual question scopes."""
    out: dict[str, dict[str, Any]] = {}
    for split in ("dev", "held_out"):
        subset = [a for a in annotations if a.split == split]
        docs = sorted({d for a in subset for d in a.document_ids})
        parent = {d: d for d in docs}

        def _find(x: str, p: dict[str, str] = parent) -> str:
            while p[x] != x:
                p[x] = p[p[x]]
                x = p[x]
            return x

        def _union(a: str, b: str, p: dict[str, str] = parent) -> None:
            ra, rb = _find(a, p), _find(b, p)
            if ra != rb:
                p[rb] = ra

        multi_edges = 0
        for a in subset:
            if len(a.document_ids) > 1:
                multi_edges += 1
            for d in a.document_ids[1:]:
                _union(a.document_ids[0], d)

        clusters_q: dict[str, int] = {}
        for a in subset:
            root = _find(a.document_ids[0])
            clusters_q[root] = clusters_q.get(root, 0) + 1

        sizes = sorted(clusters_q.values())
        out[split] = {
            "question_count": len(subset),
            "document_count": len(docs),
            "cluster_count": len(clusters_q),
            "multi_doc_questions": multi_edges,
            "largest_cluster_questions": max(sizes) if sizes else 0,
            "median_cluster_questions": float(median(sizes)) if sizes else 0.0,
        }
    return out


def sample_independent_review_subset(
    annotations: list[AnnotationRecord],
    *,
    fraction: float = 0.22,
    seed: int = 42,
) -> list[str]:
    """Deterministic stratified independent-review sample across (split, category)."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[str]] = {}
    for a in annotations:
        strata.setdefault((a.split, a.category), []).append(a.question_id)

    selected: list[str] = []
    for key in sorted(strata.keys()):
        qids = sorted(strata[key])
        rng.shuffle(qids)
        k = max(1, round(len(qids) * fraction))
        selected.extend(qids[:k])
    return sorted(selected)


def export_review_csv(
    annotations: list[AnnotationRecord],
    scopes: dict[str, AuthorizedScopeRecord],
    out_path: Path,
) -> Path:
    """Export provisional annotations to a lightweight Git-ignored CSV review sheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ReviewQueueItem.model_fields.keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for a in annotations:
            scope = scopes[a.question_id]
            item = ReviewQueueItem(
                question_id=a.question_id,
                split=a.split,
                suite=a.suite,
                category=a.category,
                question_text=a.question_text,
                authorized_scope_ids=scope.authorized_document_ids,
                reference_answer=a.reference_answer,
                atomic_claims_json=json.dumps(a.atomic_reference_claims),
                supporting_passages_json=json.dumps(
                    [s.model_dump(mode="json") for s in a.supporting_evidence]
                ),
                provenance_method=a.provenance.source_method,
                review_status=a.review_status,
            )
            writer.writerow(item.model_dump(mode="json"))
    return out_path
