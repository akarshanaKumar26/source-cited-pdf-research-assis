"""CPU performance benchmark for local all-MiniLM-L6-v2 embeddings."""

import ctypes
import ctypes.wintypes
import json
import os
import platform
import time

from intelligence.config.settings import EmbeddingConfig
from intelligence.embeddings import (
    DEFAULT_EMBEDDING_MODEL_ID,
    PINNED_MODEL_REVISION,
    SentenceTransformersProvider,
)
from intelligence.embeddings.provisioning import (
    compute_artifact_manifest,
    resolve_local_model_snapshot,
)


def _get_process_rss_mb() -> float | None:
    """Return current process working set / RSS in MB (Windows ctypes or None)."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        proc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    return None


def run_benchmark(sample_count: int = 64) -> dict[str, object]:
    snapshot_dir = resolve_local_model_snapshot(
        model_id=DEFAULT_EMBEDDING_MODEL_ID,
        revision=PINNED_MODEL_REVISION,
    )
    manifest = compute_artifact_manifest(snapshot_dir)
    storage_mb = round(sum(int(v["size_bytes"]) for v in manifest.values()) / (1024 * 1024), 2)

    chunks = [
        (
            f"Synthetic research chunk {i}: evidence-verified retrieval-augmented generation "
            "evaluates claim-level entailment and controlled abstention over source-cited PDF "
            "documents to reduce unsupported statements while preserving answer coverage."
        )
        for i in range(sample_count)
    ]

    rss_before = _get_process_rss_mb()
    provider = SentenceTransformersProvider(
        revision=PINNED_MODEL_REVISION,
        local_files_only=True,
    )

    # Cold initialization + first single query
    t0 = time.perf_counter()
    provider.embed_query("What reduces unsupported claims in PDF question answering?", EmbeddingConfig())
    cold_init_plus_query_ms = round((time.perf_counter() - t0) * 1000, 2)
    rss_after = _get_process_rss_mb()

    # Warm single-query latency (average of 5 runs)
    warm_times = []
    for _ in range(5):
        tq = time.perf_counter()
        provider.embed_query("How does controlled abstention handle insufficient evidence?", EmbeddingConfig())
        warm_times.append((time.perf_counter() - tq) * 1000)
    warm_query_avg_ms = round(sum(warm_times) / len(warm_times), 2)

    batch_results = {}
    for bs in (1, 8, 16, 32):
        cfg = EmbeddingConfig(device="cpu", batch_size=bs, normalize_embeddings=True)
        tb = time.perf_counter()
        provider.embed_texts(chunks, cfg)
        elapsed_s = time.perf_counter() - tb
        batch_results[str(bs)] = {
            "total_ms": round(elapsed_s * 1000, 2),
            "chunks_per_sec": round(sample_count / elapsed_s, 2),
        }

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "model_id": DEFAULT_EMBEDDING_MODEL_ID,
        "revision": PINNED_MODEL_REVISION,
        "device": "cpu",
        "sample_count": sample_count,
        "model_storage_mb": storage_mb,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "cold_init_plus_first_query_ms": cold_init_plus_query_ms,
        "warm_single_query_avg_ms": warm_query_avg_ms,
        "batch_results": batch_results,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
