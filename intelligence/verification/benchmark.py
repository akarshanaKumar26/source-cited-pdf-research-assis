"""CPU performance benchmark for DeBERTa NLI verification and concurrency with Ollama."""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import subprocess
import time
from ctypes import wintypes

from intelligence.verification.nli_provider import DebertaNLIProvider
from intelligence.verification.nli_provisioning import PINNED_NLI_MODEL_ID, PINNED_NLI_REVISION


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


def _get_process_rss_mib() -> float | None:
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
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except (OSError, AttributeError):
        return None
    return None


def _sample_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run_nli_benchmark() -> dict[str, object]:
    nli = DebertaNLIProvider(local_files_only=True)
    premise = "Perovskite-silicon tandem solar cells reached 33.9% power conversion efficiency in 2024."
    hypothesis = "Tandem solar cells reached 33.9% efficiency in 2024."

    t0 = time.perf_counter()
    nli.score_pair(premise, hypothesis)
    cold_init_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    single_latencies: list[float] = []
    for _ in range(5):
        ts = time.perf_counter()
        nli.score_pair(premise, hypothesis)
        single_latencies.append((time.perf_counter() - ts) * 1000.0)

    batch_results: list[dict[str, object]] = []
    for n in (1, 4, 8, 16):
        pairs = [(premise, hypothesis) for _ in range(n)]
        tb = time.perf_counter()
        nli.score_batch(pairs, batch_size=16)
        elapsed_ms = (time.perf_counter() - tb) * 1000.0
        batch_results.append(
            {
                "pair_count": n,
                "total_ms": round(elapsed_ms, 2),
                "per_pair_ms": round(elapsed_ms / n, 2),
            }
        )

    return {
        "nli_model": PINNED_NLI_MODEL_ID,
        "nli_revision": PINNED_NLI_REVISION,
        "cold_init_and_first_pair_ms": cold_init_ms,
        "warm_single_pair_mean_ms": round(statistics.mean(single_latencies), 2),
        "warm_single_pair_max_ms": round(max(single_latencies), 2),
        "batch_latencies": batch_results,
        "process_rss_mib": _get_process_rss_mib(),
        "sampled_gpu_vram_used_mib": _sample_vram_mib(),
    }


if __name__ == "__main__":
    print(json.dumps(run_nli_benchmark(), indent=2))
