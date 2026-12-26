"""Reproducible CPU benchmark for FAISS IndexFlatIP dense retrieval."""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import time
from ctypes import wintypes

import numpy as np

from intelligence.config.settings import EmbeddingConfig, RetrievalConfig
from intelligence.embeddings import (
    EXPECTED_EMBEDDING_DIMENSION,
    PINNED_MODEL_REVISION,
    SentenceTransformersProvider,
)
from intelligence.pipeline.contracts import TextChunk
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
from intelligence.retrieval.dense.faiss_store import FaissVectorStore


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_rss_bytes() -> int | None:
    if os.name != "nt":
        return None
    try:
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except (OSError, AttributeError):
        return None
    return None


def _normalized_random_vectors(
    rng: np.random.Generator, count: int, dim: int = EXPECTED_EMBEDDING_DIMENSION
) -> list[list[float]]:
    raw = rng.standard_normal(size=(count, dim), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (raw / norms).tolist()


def _synthetic_chunks(count: int, doc_id: str = "bench_doc") -> list[TextChunk]:
    text = "Benchmark synthetic evidence text."
    return [
        TextChunk(
            chunk_id=f"{doc_id}:v1:p1:c{i}",
            document_id=doc_id,
            document_version=1,
            page_number=1,
            chunk_index=i,
            text=text,
            char_start=0,
            char_end=len(text),
            token_count=5,
            tokenizer_id="bench_tok",
            chunking_config_id="bench_cfg",
        )
        for i in range(count)
    ]


def run_benchmark(
    sizes: tuple[int, ...] = (100, 1000, 10000),
    num_queries: int = 10,
    top_k: int = 5,
    seed: int = 42,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    embedder = SentenceTransformersProvider(
        revision=PINNED_MODEL_REVISION,
        local_files_only=True,
    )
    emb_config = EmbeddingConfig(device="cpu", batch_size=16, normalize_embeddings=True)
    # Warm up the model once so model-load latency is not mixed into per-query latency.
    embedder.embed_texts(["warmup query"], emb_config)

    query_texts = [
        f"How does evidence-verified retrieval handle query number {i}?"
        for i in range(num_queries)
    ]
    query_vectors = _normalized_random_vectors(rng, num_queries)

    results: list[dict[str, object]] = []
    for n in sizes:
        chunks = _synthetic_chunks(n)
        vectors = _normalized_random_vectors(rng, n)
        store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
        scope = RetrievalAuthorizationScope(
            workspace_id="ws_bench",
            authorized_document_ids=frozenset({"bench_doc"}),
            expected_document_versions={"bench_doc": 1},
        )
        retriever = FaissDenseRetriever(
            vector_store=store,
            embedder=embedder,
            embedding_config=emb_config,
            retrieval_config=RetrievalConfig(retrieval_config_id="dense_top5_v1", top_k=top_k),
        )

        t0 = time.perf_counter()
        store.add_chunks("ws_bench", chunks, vectors)
        index_build_ms = (time.perf_counter() - t0) * 1000.0

        vector_latencies_ms: list[float] = []
        for qv in query_vectors:
            tq0 = time.perf_counter()
            store.search_authorized(qv, top_k=top_k, authorization_scope=scope)
            vector_latencies_ms.append((time.perf_counter() - tq0) * 1000.0)

        e2e_latencies_ms: list[float] = []
        for idx, qt in enumerate(query_texts):
            te0 = time.perf_counter()
            retriever.retrieve_authorized(
                query_id=f"q_bench_{n}_{idx}",
                query_text=qt,
                top_k=top_k,
                authorization_scope=scope,
            )
            e2e_latencies_ms.append((time.perf_counter() - te0) * 1000.0)

        raw_vector_bytes = n * EXPECTED_EMBEDDING_DIMENSION * 4
        rss_bytes = _get_process_rss_bytes()
        results.append(
            {
                "vector_count": n,
                "dimension": EXPECTED_EMBEDDING_DIMENSION,
                "index_build_ms": round(index_build_ms, 3),
                "vector_query_mean_ms": round(statistics.mean(vector_latencies_ms), 3),
                "vector_query_max_ms": round(max(vector_latencies_ms), 3),
                "e2e_query_mean_ms": round(statistics.mean(e2e_latencies_ms), 3),
                "e2e_query_max_ms": round(max(e2e_latencies_ms), 3),
                "raw_vector_bytes": raw_vector_bytes,
                "raw_vector_mib": round(raw_vector_bytes / (1024 * 1024), 4),
                "process_rss_mib": (
                    round(rss_bytes / (1024 * 1024), 2) if rss_bytes is not None else None
                ),
            }
        )

    return {
        "seed": seed,
        "top_k": top_k,
        "num_queries": num_queries,
        "model_revision": PINNED_MODEL_REVISION,
        "benchmarks": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
