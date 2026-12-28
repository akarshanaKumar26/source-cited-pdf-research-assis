"""Windows-compatible CLI for the P7-R5-A experimental execution engine."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from intelligence.pipeline.contracts import TextChunk
from research.annotations.models import AuthorizedScopeRecord, BenchmarkBundle
from research.corpus.models import LocalCorpusManifest
from research.evaluation.schemas import AnnotationProvenance, AnnotationRecord, EvidenceSpan
from research.runner.calibration import (
    run_retrieval_calibration,
    run_verification_threshold_replay,
)
from research.runner.config import RunnerExperimentConfig
from research.runner.executor import (
    build_synthetic_adapters,
    export_experiment_outputs,
    run_experiment,
)
from research.runner.judgments import (
    IndependentJudgmentRecord,
    apply_judgments_and_coverage,
    export_blinded_judgment_sheet,
    run_deterministic_checks,
)
from research.runner.plots import generate_development_plots


def _build_synthetic_smoke_bundle() -> tuple[BenchmarkBundle, list[TextChunk]]:
    prov = AnnotationProvenance(
        author_id="synthetic_smoke",
        source_method="provisional_ai",
        created_at_utc="2026-12-28T05:30:00Z",
    )
    chunks = [
        TextChunk(
            chunk_id="doc_s1:v1:p1:c0",
            document_id="doc_s1",
            document_version=1,
            page_number=1,
            chunk_index=0,
            text="Synthetic supported finding: battery capacity is 50 kWh.",
            char_start=0,
            char_end=56,
            token_count=10,
            tokenizer_id="synthetic_tok",
            chunking_config_id="synthetic_cfg",
        )
    ]
    anns = [
        AnnotationRecord(
            question_id="q_synth_ans",
            split="dev",
            suite="ordinary_qa",
            category="direct_factual",
            document_ids=["doc_s1"],
            document_versions={"doc_s1": 1},
            question_text="What is the battery capacity?",
            expected_answerability="answerable",
            expected_abstention=False,
            reference_answer="50 kWh.",
            atomic_reference_claims=["Battery capacity is 50 kWh."],
            supporting_evidence=[
                EvidenceSpan(
                    document_id="doc_s1",
                    document_version=1,
                    page_number=1,
                    excerpt="Synthetic supported finding: battery capacity is 50 kWh.",
                )
            ],
            provenance=prov,
            review_status="provisional_ai",
        ),
        AnnotationRecord(
            question_id="q_synth_unans",
            split="dev",
            suite="ordinary_qa",
            category="unanswerable",
            document_ids=["doc_s1"],
            document_versions={"doc_s1": 1},
            question_text="What is the unanswerable FY2031 budget?",
            expected_answerability="unanswerable",
            expected_abstention=True,
            reference_answer="",
            atomic_reference_claims=[],
            supporting_evidence=[],
            provenance=prov,
            review_status="provisional_ai",
        ),
    ]
    scopes = [
        AuthorizedScopeRecord(
            question_id="q_synth_ans",
            authorized_document_ids=["doc_s1"],
            relevant_document_ids=["doc_s1"],
            document_versions={"doc_s1": 1},
        ),
        AuthorizedScopeRecord(
            question_id="q_synth_unans",
            authorized_document_ids=["doc_s1"],
            relevant_document_ids=[],
            document_versions={"doc_s1": 1},
        ),
    ]
    bundle = BenchmarkBundle(
        benchmark_version="synthetic_smoke_v1",
        corpus_version="synthetic_v1",
        corpus_manifest_sha256="a" * 64,
        ordinary_annotations=anns,
        authorized_scopes=scopes,
    )
    return bundle, chunks


def _load_dev_inputs(
    repo_root: Path,
    bundle_path: str,
    manifest_path: str,
    *,
    exclude_unresolved: bool = True,
) -> tuple[BenchmarkBundle, LocalCorpusManifest, list[str], set[str], str]:
    b_path = repo_root / bundle_path
    m_path = repo_root / manifest_path
    bundle = BenchmarkBundle.model_validate_json(b_path.read_text(encoding="utf-8"))
    manifest_raw = m_path.read_text(encoding="utf-8")
    manifest = LocalCorpusManifest.model_validate_json(manifest_raw)
    manifest_sha = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()

    excluded: set[str] = set()
    if exclude_unresolved:
        rev_path = repo_root / "research/datasets/review_state/ai_assisted_reviews.json"
        if rev_path.exists():
            revs = json.loads(rev_path.read_text(encoding="utf-8"))
            for qid, rec in revs.items():
                if rec.get("outcome") == "HUMAN_INSPECTION_REQUIRED":
                    excluded.add(qid)

    dev_doc_ids = sorted(
        {
            did
            for a in bundle.ordinary_annotations
            if a.split == "dev" and a.question_id not in excluded
            for did in a.document_ids
        }
    )
    return bundle, manifest, dev_doc_ids, excluded, manifest_sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P7-R5 Experimental Execution Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser("smoke-synthetic", help="Run A-E synthetic smoke experiment")
    p_smoke.add_argument("--out", default="research/results/smoke_synthetic")

    p_prep = sub.add_parser("prepare-corpus", help="Prepare & cache development corpus artifacts")
    p_prep.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_prep.add_argument("--manifest", default="research/datasets/corpus_manifest.json")
    p_prep.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")

    p_dev = sub.add_parser("run-dev", help="Run real A-E development experiment")
    p_dev.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_dev.add_argument("--manifest", default="research/datasets/corpus_manifest.json")
    p_dev.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")
    p_dev.add_argument("--experiment-id", default="dev_baseline_p7_r5_b")
    p_dev.add_argument("--resume", action="store_true")
    p_dev.add_argument("--retry-failed", action="store_true")
    p_dev.add_argument("--include-unresolved", action="store_true")
    p_dev.add_argument("--limit", type=int, default=0)
    p_dev.add_argument("--dense-top-k", type=int, default=5)
    p_dev.add_argument("--hybrid-top-k", type=int, default=5)
    p_dev.add_argument("--rrf-k", type=int, default=60)

    p_res = sub.add_parser("resume", help="Resume an interrupted development experiment")
    p_res.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_res.add_argument("--manifest", default="research/datasets/corpus_manifest.json")
    p_res.add_argument("--out", required=True)
    p_res.add_argument("--experiment-id", default="dev_baseline_p7_r5_b")

    p_retry = sub.add_parser("retry-failed", help="Retry failed keys for an experiment")
    p_retry.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_retry.add_argument("--manifest", default="research/datasets/corpus_manifest.json")
    p_retry.add_argument("--out", required=True)
    p_retry.add_argument("--experiment-id", default="dev_baseline_p7_r5_b")

    p_status = sub.add_parser("status", help="Inspect run_state.json for an output directory")
    p_status.add_argument("--out", required=True)

    p_ret = sub.add_parser("calibrate-retrieval", help="Run bounded retrieval calibration (k=3,5,8)")
    p_ret.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_ret.add_argument("--manifest", default="research/datasets/corpus_manifest.json")
    p_ret.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")

    p_ver = sub.add_parser(
        "calibrate-verification", help="Replay verification thresholds over cached NLI scores"
    )
    p_ver.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")

    p_expj = sub.add_parser("export-judgments", help="Export blinded judgment sheet + det. checks")
    p_expj.add_argument("--bundle", default="research/datasets/provisional_benchmark.json")
    p_expj.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")

    p_impj = sub.add_parser("import-judgments", help="Import deterministic or CSV rubric judgments")
    p_impj.add_argument("--out", default="research/results/dev_baseline_p7_r5_b")
    p_impj.add_argument("--source", required=True, help="Path to .jsonl or .csv judgments")

    p_eval = sub.add_parser("evaluate", help="Recompute metrics, CSVs, and SVG plots")
    p_eval.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    if args.command == "smoke-synthetic":
        bundle, chunks = _build_synthetic_smoke_bundle()
        cfg = RunnerExperimentConfig(
            experiment_id="smoke_synth_ae",
            benchmark_version=bundle.benchmark_version,
            benchmark_checksum=bundle.compute_content_sha256(),
            corpus_manifest_checksum="a" * 64,
            partition="synthetic",
            output_dir=args.out,
        )
        adapters = build_synthetic_adapters(chunks)
        metrics = run_experiment(cfg=cfg, bundle=bundle, adapters=adapters, repo_root=repo_root)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "prepare-corpus":
        from research.runner.real_pipeline import prepare_development_corpus_and_adapters

        bundle, manifest, dev_doc_ids, _, manifest_sha = _load_dev_inputs(
            repo_root, args.bundle, args.manifest, exclude_unresolved=False
        )
        cfg = RunnerExperimentConfig(
            experiment_id="corpus_prep_dev",
            benchmark_version=bundle.benchmark_version,
            benchmark_checksum=bundle.compute_content_sha256(),
            corpus_manifest_checksum=manifest_sha,
            partition="dev",
            output_dir=args.out,
        )
        _, stats, _ = prepare_development_corpus_and_adapters(
            cfg=cfg, manifest=manifest, target_doc_ids=dev_doc_ids, repo_root=repo_root
        )
        out_dir = cfg.resolve_output_dir(repo_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats, indent=2))
        return 0

    if args.command in {"run-dev", "resume", "retry-failed"}:
        from research.runner.real_pipeline import prepare_development_corpus_and_adapters

        excl = not getattr(args, "include_unresolved", False)
        bundle, manifest, dev_doc_ids, excluded, manifest_sha = _load_dev_inputs(
            repo_root, args.bundle, args.manifest, exclude_unresolved=excl
        )
        limit = getattr(args, "limit", 0)
        if limit > 0:
            dev_anns = sorted(
                [a for a in bundle.ordinary_annotations if a.split == "dev" and a.question_id not in excluded],
                key=lambda a: a.question_id,
            )[:limit]
            keep_ids = {a.question_id for a in dev_anns}
            excluded = excluded | {
                a.question_id
                for a in bundle.ordinary_annotations
                if a.split == "dev" and a.question_id not in keep_ids
            }

        cfg = RunnerExperimentConfig(
            experiment_id=args.experiment_id,
            benchmark_version=bundle.benchmark_version,
            benchmark_checksum=bundle.compute_content_sha256(),
            corpus_manifest_checksum=manifest_sha,
            partition="dev",
            dense_top_k=getattr(args, "dense_top_k", 5),
            hybrid_top_k=getattr(args, "hybrid_top_k", 5),
            rrf_k=getattr(args, "rrf_k", 60),
            output_dir=args.out,
        )
        _, stats, adapters = prepare_development_corpus_and_adapters(
            cfg=cfg, manifest=manifest, target_doc_ids=dev_doc_ids, repo_root=repo_root
        )
        out_dir = cfg.resolve_output_dir(repo_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        metrics = run_experiment(
            cfg=cfg,
            bundle=bundle,
            adapters=adapters,
            repo_root=repo_root,
            resume=(args.command == "resume" or getattr(args, "resume", False)),
            retry_failed=(args.command == "retry-failed" or getattr(args, "retry_failed", False)),
            workspace_id="ws_research_dev",
            excluded_question_ids=excluded,
        )
        generate_development_plots(out_dir)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "status":
        st_path = Path(args.out) / "run_state.json"
        if not st_path.exists():
            print(f"No run_state.json found at {st_path}")
            return 1
        st = json.loads(st_path.read_text(encoding="utf-8"))
        print(
            f"experiment_id={st['experiment_id']} completed={len(st['completed_keys'])} "
            f"failed={len(st['failed_keys'])} excluded={len(st.get('excluded_keys', []))}"
        )
        return 0

    if args.command == "calibrate-retrieval":
        from research.runner.real_pipeline import prepare_development_corpus_and_adapters

        bundle, manifest, dev_doc_ids, excluded, manifest_sha = _load_dev_inputs(
            repo_root, args.bundle, args.manifest, exclude_unresolved=True
        )
        cfg = RunnerExperimentConfig(
            experiment_id="ret_cal_dev",
            benchmark_version=bundle.benchmark_version,
            benchmark_checksum=bundle.compute_content_sha256(),
            corpus_manifest_checksum=manifest_sha,
            partition="dev",
            output_dir=args.out,
        )
        _, _, adapters = prepare_development_corpus_and_adapters(
            cfg=cfg, manifest=manifest, target_doc_ids=dev_doc_ids, repo_root=repo_root
        )
        res = run_retrieval_calibration(
            bundle=bundle,
            adapters=adapters,
            out_dir=repo_root / args.out,
            excluded_question_ids=excluded,
        )
        generate_development_plots(repo_root / args.out)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "calibrate-verification":
        res = run_verification_threshold_replay(out_dir=repo_root / args.out)
        generate_development_plots(repo_root / args.out)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export-judgments":
        bundle = BenchmarkBundle.model_validate_json(
            (repo_root / args.bundle).read_text(encoding="utf-8")
        )
        out_dir = repo_root / args.out
        sheet = export_blinded_judgment_sheet(out_dir=out_dir, bundle=bundle)
        det = run_deterministic_checks(out_dir=out_dir, bundle=bundle)
        print(json.dumps({"blinded_sheet": str(sheet), "deterministic_checks": len(det)}, indent=2))
        return 0

    if args.command == "import-judgments":
        out_dir = repo_root / args.out
        src = Path(args.source)
        judgments: list[IndependentJudgmentRecord] = []
        if src.suffix.lower() == ".jsonl":
            for line in src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    judgments.append(IndependentJudgmentRecord.model_validate_json(line))
        else:
            with src.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if not row.get("judge_type"):
                        continue
                    judgments.append(
                        IndependentJudgmentRecord(
                            blind_id=row["blind_id"],
                            run_key=row["blind_id"],
                            question_id=row["question_id"],
                            judge_type=row["judge_type"],  # type: ignore[arg-type]
                            judge_id=row.get("judge_id") or "human_reviewer",
                            answer_correct=(
                                row["answer_correct"].lower() == "true"
                                if row.get("answer_correct")
                                else None
                            ),
                            answer_completeness=(
                                float(row["answer_completeness"])
                                if row.get("answer_completeness")
                                else None
                            ),
                            supported_claims_count=(
                                int(row["supported_claims_count"])
                                if row.get("supported_claims_count")
                                else None
                            ),
                            notes=row.get("notes", ""),
                        )
                    )
        cov = apply_judgments_and_coverage(out_dir=out_dir, judgments=judgments)
        export_experiment_outputs(out_dir)
        print(json.dumps(cov, indent=2))
        return 0

    if args.command == "evaluate":
        out_dir = Path(args.out)
        metrics = export_experiment_outputs(out_dir)
        generate_development_plots(out_dir)
        print(json.dumps(metrics, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
