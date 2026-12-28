"""Windows-compatible CLI for the P7-R5-A experimental execution engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from intelligence.pipeline.contracts import TextChunk
from research.annotations.models import AuthorizedScopeRecord, BenchmarkBundle
from research.evaluation.schemas import AnnotationProvenance, AnnotationRecord, EvidenceSpan
from research.runner.config import RunnerExperimentConfig
from research.runner.executor import (
    build_synthetic_adapters,
    export_experiment_outputs,
    run_experiment,
)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P7-R5-A Experimental Execution Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser("smoke-synthetic", help="Run A-E synthetic smoke experiment")
    p_smoke.add_argument("--out", default="research/results/smoke_synthetic")

    p_status = sub.add_parser("status", help="Inspect run_state.json for an output directory")
    p_status.add_argument("--out", required=True)

    p_eval = sub.add_parser("evaluate", help="Recompute metrics and CSVs from predictions.jsonl")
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

    if args.command == "status":
        st_path = Path(args.out) / "run_state.json"
        if not st_path.exists():
            print(f"No run_state.json found at {st_path}")
            return 1
        st = json.loads(st_path.read_text(encoding="utf-8"))
        print(
            f"experiment_id={st['experiment_id']} completed={len(st['completed_keys'])} "
            f"failed={len(st['failed_keys'])}"
        )
        return 0

    if args.command == "evaluate":
        metrics = export_experiment_outputs(Path(args.out))
        print(json.dumps(metrics, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
