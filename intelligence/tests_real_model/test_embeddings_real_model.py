r"""Explicit real-model validation suite for sentence-transformers/all-MiniLM-L6-v2.

Runs outside default lightweight CI discovery (``intelligence/tests``).
Execute explicitly with:
    .\intelligence\.venv\Scripts\python.exe -m pytest intelligence/tests_real_model -v
"""

import socket
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from intelligence.chunking.token_chunker import MiniLMTokenChunker
from intelligence.config.settings import EmbeddingConfig
from intelligence.embeddings import (
    EXPECTED_EMBEDDING_DIMENSION,
    PINNED_MODEL_REVISION,
    SentenceTransformersProvider,
)
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def test_real_minilm_embeddings_offline_quality_and_pdf_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _block_network(*args, **kwargs):
        raise AssertionError("Unexpected outbound network attempt during local-only inference")

    monkeypatch.setattr(socket, "create_connection", _block_network)

    provider = SentenceTransformersProvider(
        revision=PINNED_MODEL_REVISION,
        local_files_only=True,
    )
    cfg = EmbeddingConfig(device="cpu", batch_size=16, normalize_embeddings=True)

    related_a = "Evidence-verified citation checking reduces hallucinated claims in PDF answers."
    related_b = "Verifying claims against source passages lowers unsupported statements in research QA."
    unrelated = "Bananas should be stored at room temperature to ripen evenly before slicing."

    batch_1 = provider.embed_texts([related_a, related_b, unrelated], cfg)
    batch_2 = provider.embed_texts([related_a, related_b, unrelated], cfg)
    single_a = provider.embed_query(related_a, cfg)

    # Shape, float32 precision, finiteness, and L2 normalization
    arr = np.asarray(batch_1, dtype=np.float32)
    assert arr.shape == (3, EXPECTED_EMBEDDING_DIMENSION)
    assert np.all(np.isfinite(arr))
    norms = np.linalg.norm(arr, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Repeatability and single vs. batch consistency
    assert np.allclose(arr, np.asarray(batch_2, dtype=np.float32), atol=1e-5)
    assert np.allclose(arr[0], np.asarray(single_a, dtype=np.float32), atol=1e-5)

    # Semantic similarity ordering
    sim_related = _cosine(batch_1[0], batch_1[1])
    sim_unrelated = _cosine(batch_1[0], batch_1[2])
    assert sim_related > sim_unrelated + 0.25, (
        f"Expected related similarity ({sim_related:.3f}) >> unrelated ({sim_unrelated:.3f})"
    )

    # End-to-end PDF extraction -> normalization -> MiniLM chunking -> real embeddings
    pdf_path = tmp_path / "real_embed.pdf"
    doc = pymupdf.open()
    for text in [
        "Page one discusses deterministic citation traceability. " * 12,
        "Page two covers controlled abstention when evidence is missing. " * 12,
    ]:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 780), text)
    doc.save(str(pdf_path))
    doc.close()

    orch = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(local_files_only=True),
        embedder=provider,
    )
    pages, chunks, embeddings = orch.ingest_document(pdf_path, "doc_real_emb", 1)
    assert len(pages) == 2
    assert len(chunks) >= 2
    assert len(embeddings) == len(chunks)
    for vec in embeddings:
        v = np.asarray(vec, dtype=np.float32)
        assert v.shape == (EXPECTED_EMBEDDING_DIMENSION,)
        assert np.all(np.isfinite(v))
        assert abs(float(np.linalg.norm(v)) - 1.0) <= 1e-4
