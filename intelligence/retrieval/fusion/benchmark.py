"""Reproducible CPU benchmark for FAISS dense, BM25 sparse, and RRF hybrid retrieval."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import sys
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
from intelligence.retrieval.dense import (
    FaissDenseRetriever,
    FaissVectorStore,
    RetrievalAuthorizationScope,
)
from intelligence.retrieval.fusion import RRFHybridRetriever
from intelligence.retrieval.sparse import BM25SparseRetriever, BM25SparseStore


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
    vocab = [
        "photovoltaic",
        "lithium",
        "verification",
        "citation",
        "abstention",
        "proton",
        "protocol",
        "turbines",
        "thermal",
        "stability",
    ]
    chunks: list[TextChunk] = []
    for i in range(count):
        w1 = vocab[i % len(vocab)]
        w2 = vocab[(i * 3 + 1) % len(vocab)]
        text = f"Synthetic evidence chunk {i} covering {w1} and {w2} metrics."
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}:v1:p1:c{i}",
                document_id=doc_id,
                document_version=1,
                page_number=1,
                chunk_index=i,
                text=text,
                char_start=0,
                char_end=len(text),
                token_count=10,
                tokenizer_id="bench_tok",
                chunking_config_id="bench_cfg",
            )
        )
    return chunks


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
    embedder.embed_texts(["warmup query"], emb_config)

    query_texts = [
        f"How does protocol verification handle photovoltaic stability query {i}?"
        for i in range(num_queries)
    ]
    query_vectors = _normalized_random_vectors(rng, num_queries)

    results: list[dict[str, object]] = []
    for n in sizes:
        chunks = _synthetic_chunks(n)
        vectors = _normalized_random_vectors(rng, n)
        scope = RetrievalAuthorizationScope(
            workspace_id="ws_bench",
            authorized_document_ids=frozenset({"bench_doc"}),
            expected_document_versions={"bench_doc": 1},
        )

        faiss_store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
        t0 = time.perf_counter()
        faiss_store.add_chunks("ws_bench", chunks, vectors)
        faiss_build_ms = (time.perf_counter() - t0) * 1000.0

        bm25_store = BM25SparseStore(k1=1.5, b=0.75)
        t1 = time.perf_counter()
        bm25_store.add_chunks("ws_bench", chunks)
        bm25_build_ms = (time.perf_counter() - t1) * 1000.0

        dense = FaissDenseRetriever(
            vector_store=faiss_store,
            embedder=embedder,
            embedding_config=emb_config,
            retrieval_config=RetrievalConfig(retrieval_config_id="dense_top5_v1", method="dense", top_k=top_k),
        )
        sparse = BM25SparseRetriever(
            sparse_store=bm25_store,
            retrieval_config=RetrievalConfig(retrieval_config_id="sparse_top5_v1", method="sparse", top_k=top_k),
        )
        hybrid = RRFHybridRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            retrieval_config=RetrievalConfig(
                retrieval_config_id="hybrid_rrf_top5_v1", method="hybrid_rrf", top_k=top_k, rrf_k=60
            ),
            dense_candidate_k=20,
            sparse_candidate_k=20,
        )

        vec_search_ms: list[float] = []
        for qv in query_vectors:
            ts = time.perf_counter()
            faiss_store.search_authorized(qv, top_k=top_k, authorization_scope=scope)
            vec_search_ms.append((time.perf_counter() - ts) * 1000.0)

        q_embed_ms: list[float] = []
        dense_e2e_ms: list[float] = []
        sparse_e2e_ms: list[float] = []
        hybrid_e2e_ms: list[float] = []

        for idx, qt in enumerate(query_texts):
            te = time.perf_counter()
            embedder.embed_texts([qt], emb_config)
            q_embed_ms.append((time.perf_counter() - te) * 1000.0)

            td = time.perf_counter()
            dense.retrieve_authorized(f"qd_{n}_{idx}", qt, top_k=top_k, authorization_scope=scope)
            dense_e2e_ms.append((time.perf_counter() - td) * 1000.0)

            ts_q = time.perf_counter()
            sparse.retrieve_authorized(f"qs_{n}_{idx}", qt, top_k=top_k, authorization_scope=scope)
            sparse_e2e_ms.append((time.perf_counter() - ts_q) * 1000.0)

            th = time.perf_counter()
            hybrid.retrieve_authorized(f"qh_{n}_{idx}", qt, top_k=top_k, authorization_scope=scope)
            hybrid_e2e_ms.append((time.perf_counter() - th) * 1000.0)

        raw_vector_bytes = n * EXPECTED_EMBEDDING_DIMENSION * 4
        rss_bytes = _get_process_rss_bytes()
        results.append(
            {
                "vector_count": n,
                "faiss_build_ms": round(faiss_build_ms, 3),
                "bm25_build_ms": round(bm25_build_ms, 3),
                "faiss_vector_search_mean_ms": round(statistics.mean(vec_search_ms), 3),
                "query_embed_mean_ms": round(statistics.mean(q_embed_ms), 3),
                "dense_e2e_mean_ms": round(statistics.mean(dense_e2e_ms), 3),
                "sparse_bm25_mean_ms": round(statistics.mean(sparse_e2e_ms), 3),
                "hybrid_rrf_e2e_mean_ms": round(statistics.mean(hybrid_e2e_ms), 3),
                "raw_vector_bytes": raw_vector_bytes,
                "raw_vector_mib": round(raw_vector_bytes / (1024 * 1024), 4),
                "process_rss_mib": round(rss_bytes / (1024 * 1024), 2) if rss_bytes is not None else None,
            }
        )

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "seed": seed,
        "top_k": top_k,
        "num_queries": num_queries,
        "model_revision": PINNED_MODEL_REVISION,
        "benchmarks": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
