"""Deterministic family- and cluster-aware provisional split assignment (P7-R2)."""

from __future__ import annotations

import random

from research.corpus.models import CorpusDocumentEntry


def assign_provisional_splits(
    entries: list[CorpusDocumentEntry],
    *,
    seed: int = 42,
    dev_fraction: float = 0.20,
) -> tuple[list[CorpusDocumentEntry], dict[str, int]]:
    """Assign eligible entries to 'dev' or 'held_out' by cluster/family without leakage."""
    if not (0.0 < dev_fraction < 1.0):
        raise ValueError("dev_fraction must be in (0.0, 1.0)")

    # Group eligible entries by multi_doc_group (if any) or document_family_id
    clusters: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        if not entry.final_eligible:
            entry.provisional_split = "excluded"
            continue
        cluster_key = entry.candidate.multi_doc_group or f"fam::{entry.candidate.document_family_id}"
        clusters.setdefault(cluster_key, []).append(idx)

    # Also merge any clusters that share a document_family_id via union-find
    fam_to_keys: dict[str, set[str]] = {}
    for key, idxs in clusters.items():
        for idx in idxs:
            fam_to_keys.setdefault(entries[idx].candidate.document_family_id, set()).add(key)

    parent = {k: k for k in clusters}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for keys in fam_to_keys.values():
        klist = sorted(keys)
        for k in klist[1:]:
            _union(klist[0], k)

    merged_clusters: dict[str, list[int]] = {}
    for key, idxs in clusters.items():
        merged_clusters.setdefault(_find(key), []).extend(idxs)

    cluster_keys = sorted(merged_clusters.keys())
    rng = random.Random(seed)
    rng.shuffle(cluster_keys)

    n_clusters = len(cluster_keys)
    n_dev_clusters = max(1, round(n_clusters * dev_fraction)) if n_clusters >= 2 else 0
    dev_keys = set(cluster_keys[:n_dev_clusters])

    for key, idxs in merged_clusters.items():
        target_split = "dev" if key in dev_keys else "held_out"
        for idx in idxs:
            entries[idx].provisional_split = target_split  # type: ignore[assignment]

    stats = {
        "total_clusters": n_clusters,
        "dev_clusters": len(dev_keys),
        "held_out_clusters": n_clusters - len(dev_keys),
    }
    return entries, stats
