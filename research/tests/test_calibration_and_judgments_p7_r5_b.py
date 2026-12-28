"""Targeted tests for P7-R5-B calibration, judgment workflow, latency accounting, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from research.runner.calibration import (
    run_retrieval_calibration,
    run_verification_threshold_replay,
)
from research.runner.cli import _build_synthetic_smoke_bundle
from research.runner.cli import main as cli_main
from research.runner.config import RunnerExperimentConfig
from research.runner.corpus_prep import PreparedCorpus, compute_corpus_stats
from research.runner.executor import build_synthetic_adapters, run_experiment
from research.runner.judgments import (
    IndependentJudgmentRecord,
    apply_judgments_and_coverage,
    export_blinded_judgment_sheet,
    make_blind_id,
    run_deterministic_checks,
)
from research.runner.plots import generate_development_plots


def test_latency_accounting_judgments_calibration_and_plots(tmp_path: Path) -> None:
    bundle, chunks = _build_synthetic_smoke_bundle()
    adapters = build_synthetic_adapters(chunks)
    out_dir = tmp_path / "run"

    cfg = RunnerExperimentConfig(
        experiment_id="test_p7_r5_b",
        benchmark_version=bundle.benchmark_version,
        benchmark_checksum=bundle.compute_content_sha256(),
        corpus_manifest_checksum="b" * 64,
        partition="synthetic",
        output_dir=str(out_dir),
    )

    # 1. Run with one excluded question and verify excluded_keys + standalone_equivalent_ms
    metrics = run_experiment(
        cfg=cfg,
        bundle=bundle,
        adapters=adapters,
        repo_root=tmp_path,
        excluded_question_ids={"q_synth_unans"},
    )
    assert metrics["groups"]["A"]["n_queries"] == 1
    state = json.loads((out_dir / "run_state.json").read_text(encoding="utf-8"))
    assert len(state["excluded_keys"]) == 5

    pred_lines = [
        json.loads(line)
        for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pred_lines) == 5
    for p in pred_lines:
        assert "incremental_ms" in p
        assert "standalone_equivalent_ms" in p
        assert p["standalone_equivalent_ms"] > 0.0

    # 2. Blinded judgment sheet + deterministic checks + import without fabricating claim support
    sheet = export_blinded_judgment_sheet(out_dir=out_dir, bundle=bundle)
    assert sheet.exists()
    det = run_deterministic_checks(out_dir=out_dir, bundle=bundle)
    assert len(det) == 5
    for d in det:
        assert d.supported_claims_count is None
        assert d.blind_id == make_blind_id(d.run_key)

    cov = apply_judgments_and_coverage(
        out_dir=out_dir,
        judgments=[
            IndependentJudgmentRecord(
                blind_id=det[0].blind_id,
                run_key=det[0].run_key,
                question_id=det[0].question_id,
                judge_type="human",
                judge_id="reviewer_1",
                answer_correct=True,
                answer_completeness=1.0,
                supported_claims_count=1,
            )
        ],
    )
    assert cov["judged_answer_correct"] == 1
    assert cov["judged_supported_claims"] == 1

    # 3. Retrieval calibration (reusing top-8)
    ret_cal = run_retrieval_calibration(
        bundle=bundle,
        adapters=adapters,
        out_dir=out_dir,
        candidate_ks=[3, 5, 8],
        candidate_rrf_ks=[30, 60],
    )
    assert (out_dir / "retrieval_calibration.json").exists()
    assert (out_dir / "retrieval_calibration.csv").exists()
    assert len(ret_cal["results"]) == 9  # 3 dense + 2*3 hybrid

    # 4. Verification threshold replay over synthetic nli_raw_scores.jsonl
    (out_dir / "nli_raw_scores.jsonl").write_text(
        json.dumps(
            {
                "run_key": "q_synth_ans::C",
                "question_id": "q_synth_ans",
                "experiment_group": "C",
                "claim_id": "c1",
                "evidence_id": "e1",
                "entailment": 0.72,
                "contradiction": 0.05,
                "neutral": 0.23,
                "margin": 0.67,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ver_cal = run_verification_threshold_replay(
        out_dir=out_dir,
        entailment_candidates=[0.65, 0.75],
        contradiction_candidates=[0.50],
        margin_candidates=[0.15],
    )
    assert len(ver_cal["candidates"]) == 2
    assert ver_cal["candidates"][0]["accepted_claims_count"] == 1
    assert ver_cal["candidates"][1]["accepted_claims_count"] == 0

    # 5. SVG plot generation
    plots = generate_development_plots(out_dir)
    assert len(plots) >= 4
    for pl in plots:
        assert "<svg" in pl.read_text(encoding="utf-8")


def test_corpus_stats_and_cli_status_evaluate(tmp_path: Path) -> None:
    prep = PreparedCorpus(
        cache_key="abc123",
        cache_hit=False,
        pages_by_doc={},
        chunks_by_doc={},
        vectors_by_doc={},
        extraction_ms=10.0,
        embedding_ms=20.0,
        index_prep_ms=5.0,
    )
    stats = compute_corpus_stats(prep)
    assert stats["total_physical_pages"] == 0
    assert stats["chunk_count"] == 0

    out_dir = tmp_path / "cli_out"
    assert cli_main(["smoke-synthetic", "--out", str(out_dir)]) == 0
    assert cli_main(["status", "--out", str(out_dir)]) == 0
    assert cli_main(["evaluate", "--out", str(out_dir)]) == 0
    assert (out_dir / "plots" / "answer_coverage_by_config.svg").exists()
