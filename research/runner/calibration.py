"""Bounded retrieval & verification calibration for P7-R5-B (development split only)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from research.annotations.models import AnnotationRecord, AuthorizedScopeRecord, BenchmarkBundle
from research.runner.executor import PipelineAdapters


def run_retrieval_calibration(
    *,
    bundle: BenchmarkBundle,
    adapters: PipelineAdapters,
    out_dir: Path,
    excluded_question_ids: set[str] | None = None,
    candidate_ks: list[int] | None = None,
    candidate_rrf_ks: list[int] | None = None,
    num_ctx: int = 2048,
    workspace_id: str = "ws_research_dev",
) -> dict[str, Any]:
    """Compare dense & hybrid_rrf across k in [3,5,8] and rrf_k in [30,60,90]."""
    ks = sorted(candidate_ks or [3, 5, 8])
    rrf_ks = sorted(candidate_rrf_ks or [30, 60, 90])
    max_k = max(ks)
    excluded = excluded_question_ids or set()

    dev_anns = sorted(
        [
            a
            for a in bundle.ordinary_annotations
            if a.split == "dev"
            and a.suite == "ordinary_qa"
            and not a.expected_abstention
            and a.question_id not in excluded
        ],
        key=lambda a: a.question_id,
    )
    scope_map: dict[str, AuthorizedScopeRecord] = {
        s.question_id: s for s in bundle.authorized_scopes
    }

    def _eval_hits(
        hits_list: list[tuple[AnnotationRecord, list[Any], float]]
    ) -> dict[int, dict[str, Any]]:
        by_k: dict[int, dict[str, Any]] = {}
        for k in ks:
            recalls: list[float] = []
            mrrs: list[float] = []
            coverages: list[float] = []
            ctx_utils: list[float] = []
            lats: list[float] = []
            for ann, hits, lat_ms in hits_list:
                top_hits = hits[:k]
                gold_docs = set(ann.document_ids)
                gold_page_pairs = {
                    (s.document_id, s.page_number) for s in ann.supporting_evidence
                }
                {s.page_number for s in ann.supporting_evidence}
                hit_docs = {h.evidence.document_id for h in top_hits}
                hit_pages = {(h.evidence.document_id, h.evidence.page_number) for h in top_hits}

                matched = False
                first_rank: int | None = None
                for idx, h in enumerate(top_hits, start=1):
                    pair = (h.evidence.document_id, h.evidence.page_number)
                    if (gold_page_pairs and pair in gold_page_pairs) or (
                        not gold_page_pairs and h.evidence.document_id in gold_docs
                    ):
                        matched = True
                        if first_rank is None:
                            first_rank = idx
                            break
                recalls.append(1.0 if matched else 0.0)
                mrrs.append((1.0 / first_rank) if first_rank else 0.0)
                if gold_page_pairs:
                    cov = len(hit_pages & gold_page_pairs) / len(gold_page_pairs)
                else:
                    cov = len(hit_docs & gold_docs) / max(1, len(gold_docs))
                coverages.append(cov)
                toks = sum(max(1, len(h.evidence.original_text.split())) for h in top_hits)
                ctx_utils.append(min(1.0, toks / max(1, num_ctx)))
                lats.append(lat_ms)

            n = max(1, len(hits_list))
            by_k[k] = {
                "n_queries": len(hits_list),
                "evidence_recall_at_k": round(sum(recalls) / n, 4),
                "mrr": round(sum(mrrs) / n, 4),
                "evidence_coverage": round(sum(coverages) / n, 4),
                "context_budget_utilization": round(sum(ctx_utils) / n, 4),
                "mean_retrieval_ms": round(sum(lats) / n, 3),
            }
        return by_k

    # 1. Dense retrieval once at max_k
    dense_runs: list[tuple[AnnotationRecord, list[Any], float]] = []
    for ann in dev_anns:
        sc = scope_map[ann.question_id]
        auth_scope = RetrievalAuthorizationScope(
            workspace_id=workspace_id,
            authorized_document_ids=sc.authorized_document_ids,
        )
        t0 = time.perf_counter()
        hits = adapters.dense_retriever.retrieve_authorized(
            query_id=f"ret_cal_dense_{ann.question_id}",
            query_text=ann.question_text,
            top_k=max_k,
            authorization_scope=auth_scope,
        )
        dense_runs.append((ann, hits, (time.perf_counter() - t0) * 1000.0))

    rows: list[dict[str, Any]] = []
    for k, m in _eval_hits(dense_runs).items():
        rows.append({"method": "dense", "top_k": k, "rrf_k": None, **m})

    # 2. Hybrid RRF once at max_k per rrf_k
    orig_rrf_k = getattr(adapters.hybrid_retriever, "_retrieval_config", None)
    for rk_val in rrf_ks:
        if orig_rrf_k is not None and hasattr(orig_rrf_k, "rrf_k"):
            orig_rrf_k.rrf_k = rk_val
        hyb_runs: list[tuple[AnnotationRecord, list[Any], float]] = []
        for ann in dev_anns:
            sc = scope_map[ann.question_id]
            auth_scope = RetrievalAuthorizationScope(
                workspace_id=workspace_id,
                authorized_document_ids=sc.authorized_document_ids,
            )
            t0 = time.perf_counter()
            hits = adapters.hybrid_retriever.retrieve_authorized(
                query_id=f"ret_cal_hyb_{rk_val}_{ann.question_id}",
                query_text=ann.question_text,
                top_k=max_k,
                authorization_scope=auth_scope,
            )
            hyb_runs.append((ann, hits, (time.perf_counter() - t0) * 1000.0))
        for k, m in _eval_hits(hyb_runs).items():
            rows.append({"method": "hybrid_rrf", "top_k": k, "rrf_k": rk_val, **m})

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "eligible_answerable_dev_queries": len(dev_anns),
        "excluded_question_ids": sorted(excluded),
        "candidate_ks": ks,
        "candidate_rrf_ks": rrf_ks,
        "results": rows,
    }
    (out_dir / "retrieval_calibration.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if rows:
        with (out_dir / "retrieval_calibration.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return result


def run_verification_threshold_replay(
    *,
    out_dir: Path,
    entailment_candidates: list[float] | None = None,
    contradiction_candidates: list[float] | None = None,
    margin_candidates: list[float] | None = None,
) -> dict[str, Any]:
    """Replay bounded NLI thresholds over cached nli_raw_scores.jsonl."""
    raw_path = out_dir / "nli_raw_scores.jsonl"
    pred_path = out_dir / "predictions.jsonl"
    if not raw_path.exists() or not pred_path.exists():
        return {
            "status": "inconclusive",
            "reason": "Missing nli_raw_scores.jsonl or predictions.jsonl",
            "recommended": {"entailment": 0.65, "contradiction": 0.50, "margin": 0.15},
            "candidates": [],
        }

    ent_grid = entailment_candidates or [0.55, 0.65, 0.75]
    con_grid = contradiction_candidates or [0.40, 0.50, 0.60]
    mar_grid = margin_candidates or [0.10, 0.15, 0.25]

    raw_by_rk: dict[str, list[dict[str, Any]]] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            raw_by_rk.setdefault(obj["run_key"], []).append(obj)

    preds_cd: list[dict[str, Any]] = []
    judged_claims_count = 0
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj["result"]["experiment_group"] in {"C", "D"}:
            preds_cd.append(obj)
            if obj["result"].get("supported_claims_count", 0) > 0:
                judged_claims_count += 1

    # Check if independent claim-level ground truth is available
    cov_path = out_dir / "judgment_coverage.json"
    indep_claims_available = False
    if cov_path.exists():
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        indep_claims_available = cov.get("judged_supported_claims", 0) > 0

    rows: list[dict[str, Any]] = []
    for ent_t in ent_grid:
        for con_t in con_grid:
            for mar_t in mar_grid:
                n_q = len(preds_cd)
                answered = 0
                false_abs = 0
                correct_abs = 0
                exp_abs_n = 0
                exp_ans_n = 0
                accepted_claims = 0
                total_scored_claims = 0

                for obj in preds_cd:
                    res = obj["result"]
                    rk = obj["run_key"]
                    exp_abs = bool(res["expected_abstention"])
                    scores = raw_by_rk.get(rk, [])
                    # A claim is accepted if any cited evidence meets entailment & margin & !contradiction
                    by_claim: dict[str, list[dict[str, Any]]] = {}
                    for s in scores:
                        by_claim.setdefault(s["claim_id"], []).append(s)

                    kept = 0
                    for cl_scores in by_claim.values():
                        total_scored_claims += 1
                        has_con = any(cs["contradiction"] >= con_t for cs in cl_scores)
                        has_ent = any(
                            cs["entailment"] >= ent_t and cs["margin"] >= mar_t
                            for cs in cl_scores
                        )
                        if has_ent and not has_con:
                            kept += 1
                    accepted_claims += kept
                    abstained = kept == 0
                    if not abstained:
                        answered += 1
                    if exp_abs:
                        exp_abs_n += 1
                        if abstained:
                            correct_abs += 1
                    else:
                        exp_ans_n += 1
                        if abstained:
                            false_abs += 1

                rows.append(
                    {
                        "entailment_threshold": ent_t,
                        "contradiction_threshold": con_t,
                        "margin_threshold": mar_t,
                        "n_queries": n_q,
                        "answer_coverage": round(answered / max(1, n_q), 4),
                        "false_abstention_rate": round(false_abs / max(1, exp_ans_n), 4),
                        "correct_abstention_rate": (
                            round(correct_abs / exp_abs_n, 4) if exp_abs_n else None
                        ),
                        "accepted_claims_count": accepted_claims,
                        "total_scored_claims": total_scored_claims,
                    }
                )

    status = "calibrated" if indep_claims_available else "inconclusive_insufficient_claim_judgments"
    out = {
        "status": status,
        "objective": "Minimize unsupported-claim acceptance while preserving useful answer coverage.",
        "provisional_baseline": {"entailment": 0.65, "contradiction": 0.50, "margin": 0.15},
        "recommended": {"entailment": 0.65, "contradiction": 0.50, "margin": 0.15},
        "candidates": rows,
    }
    (out_dir / "verification_calibration.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    if rows:
        with (out_dir / "verification_calibration.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return out
