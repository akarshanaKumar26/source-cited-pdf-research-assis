"""Targeted offline tests for P7-R5-A automated experimental execution engine."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from intelligence.chunking.interfaces import ChunkingConfig
from intelligence.config.settings import EmbeddingConfig
from intelligence.pipeline.contracts import TextChunk
from research.corpus.models import (
    CorpusCandidateRecord,
    CorpusDocumentEntry,
    LocalCorpusManifest,
)
from research.runner.cli import _build_synthetic_smoke_bundle
from research.runner.cli import main as cli_main
from research.runner.config import RunnerExperimentConfig
from research.runner.corpus_prep import compute_corpus_cache_key, prepare_corpus_artifacts
from research.runner.executor import build_synthetic_adapters, run_experiment


def test_freeze_gate_and_cache_invalidation(tmp_path: Path) -> None:
    cfg_held = RunnerExperimentConfig(
        experiment_id="held_run",
        benchmark_version="prov_v0.1",
        benchmark_checksum="a" * 64,
        corpus_manifest_checksum="b" * 64,
        partition="held_out",
    )
    with pytest.raises(PermissionError, match="Held-out execution blocked"):
        cfg_held.enforce_freeze_gate(bundle_frozen=False)
    cfg_held.enforce_freeze_gate(bundle_frozen=True)

    k1 = compute_corpus_cache_key(
        doc_checksums={"d1": "a" * 64},
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(),
        embedding_model_revision="rev1",
    )
    k2 = compute_corpus_cache_key(
        doc_checksums={"d1": "c" * 64},
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(),
        embedding_model_revision="rev1",
    )
    assert k1 != k2

    # Test prepare_corpus_artifacts miss -> cache hit
    pdf_path = tmp_path / "d1.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_textbox(pymupdf.Rect(54, 54, 540, 720), "Synthetic corpus text for caching.")
    doc.save(str(pdf_path))
    doc.close()
    import hashlib

    pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    manifest = LocalCorpusManifest(
        corpus_id="c1",
        corpus_version="1.0",
        documents=[
            CorpusDocumentEntry(
                candidate=CorpusCandidateRecord(
                    document_id="d1",
                    document_family_id="f1",
                    title="T1",
                    author_or_org="Org",
                    publication_year=2025,
                    publisher="Pub",
                    domain="energy",
                    landing_page_url="https://example.org",
                    pdf_url="https://example.org/d1.pdf",
                    access_date="2026-12-28",
                    license_id="CC-BY-4.0",
                    license_evidence_url="https://example.org/lic",
                    license_notice="CC BY 4.0",
                    attribution_requirements="Cite",
                    redistribution_status="permitted",
                    eligibility_status="eligible",
                    eligibility_justification="Valid",
                ),
                local_rel_path="d1.pdf",
                file_size_bytes=pdf_path.stat().st_size,
                sha256=pdf_sha,
                provisional_split="dev",
                final_eligible=True,
            )
        ],
    )

    class _SimpleChunker:
        def chunk_pages(self, pages, cfg):
            return [
                TextChunk(
                    chunk_id="d1:v1:p1:c0",
                    document_id="d1",
                    document_version=1,
                    page_number=1,
                    chunk_index=0,
                    text=pages[0].normalized_text,
                    char_start=0,
                    char_end=len(pages[0].normalized_text),
                    token_count=5,
                    tokenizer_id="t",
                    chunking_config_id="c",
                )
            ]

    class _SimpleEmbedder:
        def embed_texts(self, texts, cfg):
            return [[1.0] + [0.0] * 383 for _ in texts]

    prep1 = prepare_corpus_artifacts(
        manifest=manifest,
        target_doc_ids=["d1"],
        repo_root=tmp_path,
        chunker=_SimpleChunker(),
        embedder=_SimpleEmbedder(),
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(),
        embedding_model_revision="rev1",
        cache_dir=tmp_path / "cache",
    )
    assert prep1.cache_hit is False
    prep2 = prepare_corpus_artifacts(
        manifest=manifest,
        target_doc_ids=["d1"],
        repo_root=tmp_path,
        chunker=_SimpleChunker(),
        embedder=_SimpleEmbedder(),
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(),
        embedding_model_revision="rev1",
        cache_dir=tmp_path / "cache",
    )
    assert prep2.cache_hit is True
    assert prep2.cache_key == prep1.cache_key


def test_end_to_end_ae_runner_resume_failure_and_cli(tmp_path: Path) -> None:
    bundle, chunks = _build_synthetic_smoke_bundle()
    out_dir = tmp_path / "run_1"
    cfg = RunnerExperimentConfig(
        experiment_id="exp_synth_1",
        benchmark_version=bundle.benchmark_version,
        benchmark_checksum=bundle.compute_content_sha256(),
        corpus_manifest_checksum="a" * 64,
        partition="synthetic",
        configurations=["A", "B", "C", "D", "E"],
        output_dir=str(out_dir),
    )

    # First pass: simulate failure on q_synth_unans
    adapters_fail = build_synthetic_adapters(chunks, fail_on_qid="unanswerable")
    run_experiment(cfg=cfg, bundle=bundle, adapters=adapters_fail, repo_root=tmp_path)
    state_1 = json.loads((out_dir / "run_state.json").read_text(encoding="utf-8"))
    assert len(state_1["completed_keys"]) == 5  # q_synth_ans across A-E
    assert len(state_1["failed_keys"]) == 5  # q_synth_unans failed across A-E
    assert (out_dir / "execution_errors.jsonl").exists()

    # Incompatible config must be rejected on resume
    bad_cfg = cfg.model_copy(update={"seed": 999})
    with pytest.raises(ValueError, match="Incompatible experiment configuration"):
        run_experiment(
            cfg=bad_cfg, bundle=bundle, adapters=adapters_fail, repo_root=tmp_path, resume=True
        )

    # Retry failed with working adapters -> completes all 10 keys without duplicating first 5
    adapters_ok = build_synthetic_adapters(chunks)
    metrics = run_experiment(
        cfg=cfg, bundle=bundle, adapters=adapters_ok, repo_root=tmp_path, retry_failed=True
    )
    state_2 = json.loads((out_dir / "run_state.json").read_text(encoding="utf-8"))
    assert len(state_2["completed_keys"]) == 10
    assert len(state_2["failed_keys"]) == 0
    assert metrics["groups"]["C"]["n_queries"] == 2
    assert metrics["groups"]["C"]["citations_and_answers"]["conditional_answer_correctness"] is None

    for fname in (
        "experiment_manifest.json",
        "predictions.jsonl",
        "metrics.json",
        "per_question_results.csv",
        "configuration_summary.csv",
        "performance_summary.csv",
        "run_state.json",
    ):
        assert (out_dir / fname).exists()

    # Test CLI subcommands
    cli_out = tmp_path / "cli_smoke"
    assert cli_main(["smoke-synthetic", "--out", str(cli_out)]) == 0
    assert cli_main(["status", "--out", str(cli_out)]) == 0
    assert cli_main(["evaluate", "--out", str(cli_out)]) == 0
