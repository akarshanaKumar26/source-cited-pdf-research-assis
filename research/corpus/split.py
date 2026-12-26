"""Deterministic family- and cluster-aware provisional split assignment and near-dup audit."""

from __future__ import annotations

import random
import re
from pathlib import Path

from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from research.corpus.models import CorpusDocumentEntry, CorpusSplit

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _title_tokens(title: str) -> set[str]:
    return set(_WORD_RE.findall(title.casefold()))


def _shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.casefold())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def detect_near_duplicates(
    entries: list[CorpusDocumentEntry],
    repo_root: Path,
    *,
    title_threshold: float = 0.75,
    shingle_threshold: float = 0.40,
) -> list[dict[str, object]]:
    """Lightweight deterministic near-duplicate review heuristic (not definitive proof)."""
    eligible = [e for e in entries if e.final_eligible and e.local_rel_path]
    ext = PyMuPDFExtractor()
    norm = DeterministicTextNormalizer()
    fingerprints: dict[str, tuple[set[str], set[tuple[str, ...]]]] = {}

    for e in eligible:
        p = repo_root / str(e.local_rel_path)
        sample_text = ""
        if p.exists():
            pages = ext.extract_pages(p, e.candidate.document_id, e.candidate.document_version)
            sample_text = " ".join(
                norm.normalize_page(pg).normalized_text for pg in pages[:2]
            )[:2500]
        fingerprints[e.candidate.document_id] = (
            _title_tokens(e.candidate.title),
            _shingles(sample_text, k=5),
        )

    flagged: list[dict[str, object]] = []
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            d1, d2 = eligible[i], eligible[j]
            id1, id2 = d1.candidate.document_id, d2.candidate.document_id
            t1, s1 = fingerprints[id1]
            t2, s2 = fingerprints[id2]
            t_sim = _jaccard(t1, t2)
            s_sim = _jaccard(s1, s2)
            if t_sim >= title_threshold or s_sim >= shingle_threshold:
                flagged.append(
                    {
                        "doc_1": id1,
                        "doc_2": id2,
                        "title_jaccard": round(t_sim, 4),
                        "shingle5_jaccard": round(s_sim, 4),
                        "same_split": d1.provisional_split == d2.provisional_split,
                        "same_multi_doc_group": (
                            d1.candidate.multi_doc_group is not None
                            and d1.candidate.multi_doc_group == d2.candidate.multi_doc_group
                        ),
                    }
                )
    return flagged


def assign_provisional_splits(
    entries: list[CorpusDocumentEntry],
    *,
    seed: int = 42,
    dev_fraction: float = 0.20,
    preserved_splits: dict[str, CorpusSplit] | None = None,
) -> tuple[list[CorpusDocumentEntry], dict[str, int]]:
    """Assign eligible entries to 'dev' or 'held_out' by cluster/family, preserving prior splits."""
    if not (0.0 < dev_fraction < 1.0):
        raise ValueError("dev_fraction must be in (0.0, 1.0)")

    clusters: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        if not entry.final_eligible:
            entry.provisional_split = "excluded"
            continue
        cluster_key = entry.candidate.multi_doc_group or f"fam::{entry.candidate.document_family_id}"
        clusters.setdefault(cluster_key, []).append(idx)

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

    preserved = preserved_splits or {}
    unassigned_keys: list[str] = []
    dev_keys: set[str] = set()
    held_keys: set[str] = set()

    for key, idxs in sorted(merged_clusters.items()):
        existing = {
            preserved[entries[i].candidate.document_id]
            for i in idxs
            if entries[i].candidate.document_id in preserved
            and preserved[entries[i].candidate.document_id] in {"dev", "held_out"}
        }
        if len(existing) == 1:
            split_val = next(iter(existing))
            if split_val == "dev":
                dev_keys.add(key)
            else:
                held_keys.add(key)
        else:
            unassigned_keys.append(key)

    rng = random.Random(seed)
    rng.shuffle(unassigned_keys)
    n_clusters = len(merged_clusters)
    target_dev = max(1, round(n_clusters * dev_fraction)) if n_clusters >= 2 else 0
    needed_dev = max(0, target_dev - len(dev_keys))
    for k in unassigned_keys[:needed_dev]:
        dev_keys.add(k)
    for k in unassigned_keys[needed_dev:]:
        held_keys.add(k)

    for key, idxs in merged_clusters.items():
        target_split: CorpusSplit = "dev" if key in dev_keys else "held_out"
        for idx in idxs:
            entries[idx].provisional_split = target_split

    stats = {
        "total_clusters": n_clusters,
        "dev_clusters": len(dev_keys),
        "held_out_clusters": len(held_keys),
    }
    return entries, stats
