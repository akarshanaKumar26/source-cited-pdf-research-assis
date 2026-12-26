"""Reproducible local benchmark comparing Qwen3 4B vs Qwen3 1.7B via Ollama."""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from typing import Any

import httpx
from pydantic import ValidationError

from intelligence.citations.evidence_ids import build_evidence_reference
from intelligence.config.settings import ModelProviderConfig
from intelligence.generation.context_builder import EvidenceContextBuilder
from intelligence.generation.prompts import PROMPT_VERSION, build_rag_prompts
from intelligence.generation.structured_generator import StructuredAnswerDraft
from intelligence.pipeline.contracts import RetrievedEvidence, TextChunk
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError
from intelligence.providers.ollama_provider import OllamaLLMProvider, strip_thinking_traces
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope


def _unload_model(base_url: str, model: str) -> None:
    try:
        httpx.post(
            f"{base_url}/api/generate",
            json={"model": model, "keep_alive": 0},
            trust_env=False,
            timeout=15.0,
        )
        time.sleep(1.5)
    except httpx.HTTPError:
        pass


def _sample_ollama_ps(base_url: str) -> list[dict[str, Any]]:
    try:
        res = httpx.get(f"{base_url}/api/ps", trust_env=False, timeout=5.0)
        if res.status_code == 200:
            return list(res.json().get("models", []))
    except httpx.HTTPError:
        pass
    return []


def _sample_ollama_ram_mib() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Process -Name 'ollama*' -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Sum).Sum",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out and out.isdigit():
            return round(int(out) / (1024 * 1024), 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _sample_gpu_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _measure_streaming_ttft_ms(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    num_ctx: int,
    num_predict: int,
) -> float | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "think": False,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0.0, "seed": 42},
    }
    t0 = time.perf_counter()
    try:
        with (
            httpx.Client(timeout=120.0, trust_env=False, follow_redirects=False) as client,
            client.stream("POST", f"{base_url}/api/chat", json=payload) as resp,
        ):
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    if msg.get("content") or chunk.get("done"):
                        return round((time.perf_counter() - t0) * 1000.0, 2)
    except (httpx.HTTPError, json.JSONDecodeError):
        return None
    return None


def _build_benchmark_cases() -> list[tuple[str, str, list[RetrievedEvidence], RetrievalAuthorizationScope]]:
    c_solar = TextChunk(
        chunk_id="bench_doc:v1:p1:c0",
        document_id="bench_doc",
        document_version=1,
        page_number=1,
        chunk_index=0,
        text="Perovskite-silicon tandem solar cells reached 33.9% power conversion efficiency in 2024.",
        char_start=0,
        char_end=88,
        token_count=18,
        tokenizer_id="bench_tok",
        chunking_config_id="bench_cfg",
    )
    c_bat = TextChunk(
        chunk_id="bench_doc:v1:p2:c0",
        document_id="bench_doc",
        document_version=1,
        page_number=2,
        chunk_index=0,
        text="Protocol XR-409B requires lithium iron phosphate cells to operate below 45 degrees Celsius.",
        char_start=0,
        char_end=89,
        token_count=18,
        tokenizer_id="bench_tok",
        chunking_config_id="bench_cfg",
    )
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_bench",
        authorized_document_ids=frozenset({"bench_doc"}),
        expected_document_versions={"bench_doc": 1},
    )
    hits_1 = [
        RetrievedEvidence(
            query_id="q_bench_1",
            retrieval_config_id="dense_top5_v1",
            evidence=build_evidence_reference("q_bench_1", c_solar),
            retrieval_method="dense",
            score=0.85,
            score_semantics="cosine_similarity_higher_is_better",
            rank=1,
        )
    ]
    hits_2 = [
        RetrievedEvidence(
            query_id="q_bench_2",
            retrieval_config_id="dense_top5_v1",
            evidence=build_evidence_reference("q_bench_2", c_bat),
            retrieval_method="dense",
            score=0.88,
            score_semantics="cosine_similarity_higher_is_better",
            rank=1,
        )
    ]
    return [
        ("q_bench_1", "What efficiency did perovskite-silicon tandem solar cells reach in 2024?", hits_1, scope),
        ("q_bench_2", "What maximum operating temperature does Protocol XR-409B specify?", hits_2, scope),
    ]


def run_ollama_benchmark(
    models: tuple[str, ...] = ("qwen3:4b", "qwen3:1.7b"),
    context_lengths: tuple[int, ...] = (2048, 4096),
) -> dict[str, object]:
    base_url = "http://127.0.0.1:11434"
    provider = OllamaLLMProvider()
    cases = _build_benchmark_cases()
    schema = StructuredAnswerDraft.model_json_schema()
    results: list[dict[str, Any]] = []

    for model in models:
        for num_ctx in context_lengths:
            _unload_model(base_url, model)
            cfg = ModelProviderConfig(
                base_url=base_url,
                generator_model_id=model,
                prompt_version=PROMPT_VERSION,
                timeout_seconds=300.0,
                num_ctx=num_ctx,
                num_predict=256,
                temperature=0.0,
                seed=42,
                think=False,
            )

            cold_ms: float | None = None
            warm_latencies_ms: list[float] = []
            prompt_tps: list[float] = []
            gen_tps: list[float] = []
            ttfts_ms: list[float] = []
            json_valid = 0
            cit_valid = 0
            total_runs = 0
            errors: list[str] = []
            ps_snapshot: list[dict[str, Any]] = []
            vram_mib: int | None = None
            ram_mib: float | None = None

            # Run 1 cold + 2 warm repetitions per case
            for rep in range(3):
                for _qid, qtext, hits, scope in cases:
                    built = EvidenceContextBuilder(
                        max_context_tokens=num_ctx, output_reserve_tokens=256
                    ).build(question_text=qtext, retrieved_evidence=hits, authorization_scope=scope)
                    sys_p, usr_p = build_rag_prompts(
                        question_text=qtext, evidence_text_block=built.evidence_text_block
                    )

                    t0 = time.perf_counter()
                    try:
                        res = provider.generate_structured_with_metrics(
                            sys_p, usr_p, cfg, model_id=model, format_schema=schema
                        )
                    except (ProviderUnavailableError, ContractValidationError) as exc:
                        total_runs += 1
                        errors.append(str(exc))
                        continue
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    total_runs += 1

                    if rep == 0 and cold_ms is None:
                        cold_ms = round(elapsed_ms, 2)
                        ps_snapshot = _sample_ollama_ps(base_url)
                        vram_mib = _sample_gpu_vram_mib()
                        ram_mib = _sample_ollama_ram_mib()
                    else:
                        warm_latencies_ms.append(elapsed_ms)

                    if res.prompt_eval_count and res.prompt_eval_duration_ns:
                        prompt_tps.append(res.prompt_eval_count / (res.prompt_eval_duration_ns / 1e9))
                    if res.eval_count and res.eval_duration_ns:
                        gen_tps.append(res.eval_count / (res.eval_duration_ns / 1e9))

                    try:
                        parsed = StructuredAnswerDraft.model_validate_json(strip_thinking_traces(res.content))
                        json_valid += 1
                        allowed = set(built.evidence_by_id.keys())
                        all_cits = [eid for s in parsed.statements for eid in s.cited_evidence_ids]
                        if all_cits and all(eid in allowed for eid in all_cits):
                            cit_valid += 1
                    except (ValidationError, ValueError):
                        json_valid += 0

                    if rep == 1:
                        ttft = _measure_streaming_ttft_ms(
                            base_url=base_url,
                            model=model,
                            system_prompt=sys_p,
                            user_prompt=usr_p,
                            num_ctx=num_ctx,
                            num_predict=256,
                        )
                        if ttft is not None:
                            ttfts_ms.append(ttft)

            _unload_model(base_url, model)
            results.append(
                {
                    "model": model,
                    "num_ctx": num_ctx,
                    "cold_init_ms": cold_ms,
                    "warm_mean_ms": round(statistics.mean(warm_latencies_ms), 2) if warm_latencies_ms else None,
                    "streaming_ttft_mean_ms": round(statistics.mean(ttfts_ms), 2) if ttfts_ms else None,
                    "prompt_tps_mean": round(statistics.mean(prompt_tps), 2) if prompt_tps else None,
                    "gen_tps_mean": round(statistics.mean(gen_tps), 2) if gen_tps else None,
                    "json_valid_rate": f"{json_valid}/{total_runs}",
                    "citation_valid_rate": f"{cit_valid}/{total_runs}",
                    "errors": errors,
                    "sampled_gpu_vram_used_mib": vram_mib,
                    "sampled_ollama_ram_mib": ram_mib,
                    "ollama_ps": [
                        {
                            "name": m.get("name"),
                            "size_bytes": m.get("size"),
                            "size_vram_bytes": m.get("size_vram"),
                            "context_length": m.get("context_length"),
                        }
                        for m in ps_snapshot
                    ],
                }
            )

    return {"endpoint": base_url, "benchmarks": results}


if __name__ == "__main__":
    print(json.dumps(run_ollama_benchmark(), indent=2))
