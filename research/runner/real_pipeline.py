"""Real local intelligence wiring for P7-R5-B development experiments & calibration."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from intelligence.config.settings import (
    ChunkingConfig,
    EmbeddingConfig,
    IntelligenceConfig,
    ModelProviderConfig,
    RetrievalConfig,
)
from research.corpus.models import LocalCorpusManifest
from research.runner.config import RunnerExperimentConfig
from research.runner.corpus_prep import (
    PreparedCorpus,
    compute_corpus_stats,
    prepare_corpus_artifacts,
)
from research.runner.executor import PipelineAdapters, _sample_process_rss_mib


def prepare_development_corpus_and_adapters(
    *,
    cfg: RunnerExperimentConfig,
    manifest: LocalCorpusManifest,
    target_doc_ids: list[str],
    repo_root: Path,
    workspace_id: str = "ws_research_dev",
    offline: bool = True,
) -> tuple[PreparedCorpus, dict[str, Any], PipelineAdapters]:
    """Prepare cached corpus artifacts, build FAISS/BM25/RRF indices, and wire real models."""
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from intelligence.abstention.selective_answerer import ConservativeSelectiveAnswerer
    from intelligence.chunking.token_chunker import MiniLMTokenChunker
    from intelligence.citations.resolver import DeterministicCitationResolver
    from intelligence.embeddings.sentence_transformers_provider import SentenceTransformersProvider
    from intelligence.generation.structured_generator import OllamaAnswerGenerator
    from intelligence.providers.ollama_provider import OllamaLLMProvider
    from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
    from intelligence.retrieval.dense.faiss_store import FaissVectorStore
    from intelligence.retrieval.fusion.rrf_retriever import RRFHybridRetriever
    from intelligence.retrieval.sparse.bm25_retriever import BM25SparseRetriever, BM25SparseStore
    from intelligence.verification.claim_extractor import AtomicClaimExtractor
    from intelligence.verification.nli_provider import DebertaNLIProvider
    from intelligence.verification.nli_verifier import NLIEvidenceVerifier

    t_init0 = time.perf_counter()
    chunker = MiniLMTokenChunker()
    embedder = SentenceTransformersProvider()
    llm_provider = OllamaLLMProvider()
    generator = OllamaAnswerGenerator(provider=llm_provider)
    nli_provider = DebertaNLIProvider()
    verifier = NLIEvidenceVerifier(nli_provider=nli_provider)
    model_init_ms = (time.perf_counter() - t_init0) * 1000.0

    cache_dir = repo_root / "research" / "datasets" / "cache"
    prepared = prepare_corpus_artifacts(
        manifest=manifest,
        target_doc_ids=target_doc_ids,
        repo_root=repo_root,
        chunker=chunker,
        embedder=embedder,
        chunking_config=cfg.chunking,
        embedding_config=cfg.embeddings,
        embedding_model_revision=cfg.embedding_model_revision,
        cache_dir=cache_dir,
        verify_pdf_hashes=True,
    )

    t_idx0 = time.perf_counter()
    faiss_store = FaissVectorStore()
    sparse_store = BM25SparseStore()
    for did in sorted(prepared.chunks_by_doc.keys()):
        chunks = prepared.chunks_by_doc[did]
        vectors = prepared.vectors_by_doc[did]
        if chunks:
            faiss_store.add_chunks(workspace_id, chunks, vectors)
            sparse_store.add_chunks(workspace_id, chunks)
    prepared.index_prep_ms = (time.perf_counter() - t_idx0) * 1000.0
    prepared.peak_rss_mib = _sample_process_rss_mib()

    dense_cfg = RetrievalConfig(
        retrieval_config_id="dense_faiss_dev_v1",
        method="dense",
        top_k=cfg.dense_top_k,
    )
    sparse_cfg = RetrievalConfig(
        retrieval_config_id="sparse_bm25_dev_v1",
        method="sparse",
        top_k=cfg.hybrid_top_k,
    )
    hybrid_cfg = RetrievalConfig(
        retrieval_config_id="hybrid_rrf_dev_v1",
        method="hybrid_rrf",
        top_k=cfg.hybrid_top_k,
        rrf_k=cfg.rrf_k,
    )

    dense = FaissDenseRetriever(
        vector_store=faiss_store,
        embedder=embedder,
        embedding_config=cfg.embeddings,
        retrieval_config=dense_cfg,
    )
    sparse = BM25SparseRetriever(sparse_store=sparse_store, retrieval_config=sparse_cfg)
    hybrid = RRFHybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse,
        retrieval_config=hybrid_cfg,
        dense_candidate_k=cfg.dense_candidate_k,
        sparse_candidate_k=cfg.sparse_candidate_k,
    )

    model_cfg = ModelProviderConfig(
        model_id=cfg.generator_model_id,
        temperature=cfg.temperature,
        num_ctx=cfg.num_ctx,
        num_predict=cfg.num_predict,
        timeout_seconds=cfg.timeout_seconds,
    )
    intel_cfg = IntelligenceConfig(
        chunking=ChunkingConfig.model_validate(cfg.chunking.model_dump()),
        embeddings=EmbeddingConfig.model_validate(cfg.embeddings.model_dump()),
        retrieval=dense_cfg,
        model_provider=model_cfg,
    )

    adapters = PipelineAdapters(
        config=intel_cfg,
        embedder=embedder,
        dense_retriever=dense,
        sparse_retriever=sparse,
        hybrid_retriever=hybrid,
        llm_provider=llm_provider,
        generator=generator,
        verifier=verifier,
        claim_extractor=AtomicClaimExtractor(),
        citation_resolver=DeterministicCitationResolver(),
        selective_answerer=ConservativeSelectiveAnswerer(),
        model_init_ms=model_init_ms,
    )
    stats = compute_corpus_stats(prepared)
    return prepared, stats, adapters
