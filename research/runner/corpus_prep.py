"""Cache-aware corpus preparation pipeline reusing intelligence extractors & embedders."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intelligence.config.settings import ChunkingConfig, EmbeddingConfig
from intelligence.embeddings.interfaces import EmbeddingProvider
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.contracts import PageExtraction, TextChunk
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from research.corpus.models import LocalCorpusManifest


@dataclass(slots=True)
class PreparedCorpus:
    """In-memory prepared corpus artifacts and preparation latencies."""

    cache_key: str
    cache_hit: bool
    pages_by_doc: dict[str, list[PageExtraction]]
    chunks_by_doc: dict[str, list[TextChunk]]
    vectors_by_doc: dict[str, list[list[float]]]
    extraction_ms: float
    embedding_ms: float
    index_prep_ms: float
    cache_file: Path | None = None
    peak_rss_mib: float | None = None


def compute_corpus_stats(prepared: PreparedCorpus) -> dict[str, Any]:
    """Compute physical pages, text volume, chunk-length distribution, and cache size."""
    all_pages = [p for plist in prepared.pages_by_doc.values() for p in plist]
    all_chunks = [c for clist in prepared.chunks_by_doc.values() for c in clist]
    char_lens = sorted(len(c.text) for c in all_chunks)
    tok_lens = sorted(c.token_count for c in all_chunks)

    def _pct(vals: list[int], q: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, max(0, round(q * (len(vals) - 1))))
        return float(vals[idx])

    cache_bytes = (
        prepared.cache_file.stat().st_size
        if prepared.cache_file is not None and prepared.cache_file.exists()
        else 0
    )
    return {
        "cache_key": prepared.cache_key,
        "cache_hit": prepared.cache_hit,
        "document_count": len(prepared.pages_by_doc),
        "total_physical_pages": len(all_pages),
        "extracted_text_chars": sum(len(p.normalized_text or p.raw_text) for p in all_pages),
        "chunk_count": len(all_chunks),
        "chunk_char_length": {
            "min": min(char_lens) if char_lens else 0,
            "p50": _pct(char_lens, 0.50),
            "p95": _pct(char_lens, 0.95),
            "max": max(char_lens) if char_lens else 0,
            "mean": round(sum(char_lens) / len(char_lens), 2) if char_lens else 0.0,
        },
        "chunk_token_length": {
            "min": min(tok_lens) if tok_lens else 0,
            "p50": _pct(tok_lens, 0.50),
            "p95": _pct(tok_lens, 0.95),
            "max": max(tok_lens) if tok_lens else 0,
            "mean": round(sum(tok_lens) / len(tok_lens), 2) if tok_lens else 0.0,
        },
        "extraction_ms": round(prepared.extraction_ms, 3),
        "embedding_ms": round(prepared.embedding_ms, 3),
        "index_prep_ms": round(prepared.index_prep_ms, 3),
        "cache_size_bytes": cache_bytes,
        "cache_size_mib": round(cache_bytes / (1024 * 1024), 3),
        "peak_rss_mib": prepared.peak_rss_mib,
    }


def compute_corpus_cache_key(
    *,
    doc_checksums: dict[str, str],
    chunking_config: ChunkingConfig,
    embedding_config: EmbeddingConfig,
    embedding_model_revision: str,
) -> str:
    """Compute deterministic cache key invalidating on any PDF, chunking, or model change."""
    payload = {
        "doc_checksums": dict(sorted(doc_checksums.items())),
        "chunking": chunking_config.model_dump(mode="json"),
        "embeddings": embedding_config.model_dump(mode="json"),
        "embedding_model_revision": embedding_model_revision,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def prepare_corpus_artifacts(
    *,
    manifest: LocalCorpusManifest,
    target_doc_ids: list[str],
    repo_root: Path,
    chunker: Any,
    embedder: EmbeddingProvider,
    chunking_config: ChunkingConfig,
    embedding_config: EmbeddingConfig,
    embedding_model_revision: str,
    cache_dir: Path,
    verify_pdf_hashes: bool = True,
) -> PreparedCorpus:
    """Extract, normalize, chunk, and embed target documents with deterministic caching."""
    entries_by_id = {e.candidate.document_id: e for e in manifest.documents}
    doc_checksums: dict[str, str] = {}
    for did in sorted(set(target_doc_ids)):
        entry = entries_by_id.get(did)
        if entry is None or not entry.final_eligible or not entry.local_rel_path or not entry.sha256:
            raise ValueError(f"Document {did} is missing or ineligible in corpus manifest")
        pdf_path = repo_root / entry.local_rel_path
        if verify_pdf_hashes:
            actual_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            if actual_sha != entry.sha256:
                raise ValueError(
                    f"PDF checksum mismatch for {did}: {actual_sha} != {entry.sha256}"
                )
        doc_checksums[did] = entry.sha256

    cache_key = compute_corpus_cache_key(
        doc_checksums=doc_checksums,
        chunking_config=chunking_config,
        embedding_config=embedding_config,
        embedding_model_revision=embedding_model_revision,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"

    if cache_file.exists():
        t0 = time.perf_counter()
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        pages_by_doc = {
            did: [PageExtraction.model_validate(p) for p in plist]
            for did, plist in raw["pages_by_doc"].items()
        }
        chunks_by_doc = {
            did: [TextChunk.model_validate(c) for c in clist]
            for did, clist in raw["chunks_by_doc"].items()
        }
        vectors_by_doc = raw["vectors_by_doc"]
        load_ms = (time.perf_counter() - t0) * 1000.0
        return PreparedCorpus(
            cache_key=cache_key,
            cache_hit=True,
            pages_by_doc=pages_by_doc,
            chunks_by_doc=chunks_by_doc,
            vectors_by_doc=vectors_by_doc,
            extraction_ms=load_ms,
            embedding_ms=0.0,
            index_prep_ms=0.0,
            cache_file=cache_file,
        )

    extractor = PyMuPDFExtractor()
    normalizer = DeterministicTextNormalizer()
    pages_by_doc = {}
    chunks_by_doc = {}
    vectors_by_doc = {}

    t_ext0 = time.perf_counter()
    for did in sorted(doc_checksums.keys()):
        entry = entries_by_id[did]
        pdf_path = repo_root / str(entry.local_rel_path)
        raw_pages = extractor.extract_pages(pdf_path, did, entry.candidate.document_version)
        norm_pages = [normalizer.normalize_page(p) for p in raw_pages]
        chunks = chunker.chunk_pages(norm_pages, chunking_config)
        pages_by_doc[did] = norm_pages
        chunks_by_doc[did] = chunks
    extraction_ms = (time.perf_counter() - t_ext0) * 1000.0

    t_emb0 = time.perf_counter()
    for did in sorted(chunks_by_doc.keys()):
        chunks = chunks_by_doc[did]
        vectors_by_doc[did] = (
            embedder.embed_texts([c.text for c in chunks], embedding_config) if chunks else []
        )
    embedding_ms = (time.perf_counter() - t_emb0) * 1000.0

    tmp_file = cache_file.with_suffix(".json.tmp")
    payload = {
        "cache_key": cache_key,
        "pages_by_doc": {
            did: [p.model_dump(mode="json") for p in plist]
            for did, plist in pages_by_doc.items()
        },
        "chunks_by_doc": {
            did: [c.model_dump(mode="json") for c in clist]
            for did, clist in chunks_by_doc.items()
        },
        "vectors_by_doc": vectors_by_doc,
    }
    tmp_file.write_text(json.dumps(payload), encoding="utf-8")
    tmp_file.replace(cache_file)

    return PreparedCorpus(
        cache_key=cache_key,
        cache_hit=False,
        pages_by_doc=pages_by_doc,
        chunks_by_doc=chunks_by_doc,
        vectors_by_doc=vectors_by_doc,
        extraction_ms=extraction_ms,
        embedding_ms=embedding_ms,
        index_prep_ms=0.0,
        cache_file=cache_file,
    )
