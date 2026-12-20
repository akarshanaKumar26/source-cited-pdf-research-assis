"""Lightweight unit tests for SentenceTransformersProvider (no PyTorch or model weights)."""

import math
from pathlib import Path
from typing import Any

import pytest

from intelligence.config.settings import ChunkingConfig, EmbeddingConfig
from intelligence.embeddings import (
    EXPECTED_EMBEDDING_DIMENSION,
    EmbeddingProvider,
    SentenceTransformersProvider,
    validate_embedding_vectors,
)
from intelligence.pipeline.contracts import PageExtraction, TextChunk
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator


def _unit_vec(seed: float = 0.0, dim: int = EXPECTED_EMBEDDING_DIMENSION) -> list[float]:
    raw = [math.sin(seed + i * 0.05) + 0.1 for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class _FakeModel:
    def __init__(
        self,
        *,
        fail_encode: bool = False,
        dim: int = EXPECTED_EMBEDDING_DIMENSION,
        return_unnormalized: bool = False,
        return_nan: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        self.fail_encode = fail_encode
        self.dim = dim
        self.return_unnormalized = return_unnormalized
        self.return_nan = return_nan
        self.max_tokens = max_tokens
        self.calls: list[tuple[list[str], int, bool]] = []

    def tokenizer(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> dict[str, Any]:
        count = max(1, len(text.split())) + (2 if add_special_tokens else 0)
        if self.max_tokens is not None and count > self.max_tokens:
            return {"input_ids": list(range(count))}
        return {"input_ids": list(range(count))}

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        self.calls.append((list(texts), batch_size, normalize_embeddings))
        if self.fail_encode:
            raise RuntimeError("Simulated inference crash")
        out: list[list[float]] = []
        for idx, _text in enumerate(texts):
            vec = _unit_vec(seed=float(idx), dim=self.dim)
            if self.return_unnormalized:
                vec = [v * 3.0 for v in vec]
            if self.return_nan:
                vec[0] = float("nan")
            out.append(vec)
        return out


def test_protocol_compatibility_lazy_load_and_model_reuse() -> None:
    load_count = 0
    fake_model = _FakeModel()

    def _loader(
        model_id: str,
        device: str,
        revision: str,
        model_path: Path | None,
        local_files_only: bool,
    ) -> _FakeModel:
        nonlocal load_count
        load_count += 1
        assert device == "cpu"
        assert local_files_only is True
        return fake_model

    provider = SentenceTransformersProvider(model_loader=_loader)
    assert isinstance(provider, EmbeddingProvider)
    assert provider.model_loaded is False

    cfg = EmbeddingConfig(batch_size=8)
    # Empty collection must not load model or fabricate vectors.
    assert provider.embed_texts([], cfg) == []
    assert load_count == 0

    vecs = provider.embed_texts(["first text", "second text"], cfg)
    assert load_count == 1
    assert provider.model_loaded is True
    assert len(vecs) == 2
    assert vecs[0] != vecs[1]
    assert fake_model.calls[0] == (["first text", "second text"], 8, True)

    q_vec = provider.embed_query("query text", cfg)
    assert load_count == 1  # model reused
    assert len(q_vec) == EXPECTED_EMBEDDING_DIMENSION


def test_vector_validation_rejects_bad_dim_norm_zero_and_non_finite() -> None:
    with pytest.raises(ContractValidationError, match="count mismatch"):
        validate_embedding_vectors([_unit_vec()], expected_count=2)

    with pytest.raises(ContractValidationError, match="dimension 10"):
        validate_embedding_vectors([[0.1] * 10], expected_count=1)

    with pytest.raises(ContractValidationError, match="non-finite"):
        bad = _unit_vec()
        bad[5] = float("inf")
        validate_embedding_vectors([bad], expected_count=1)

    with pytest.raises(ContractValidationError, match="zero vector"):
        validate_embedding_vectors([[0.0] * EXPECTED_EMBEDDING_DIMENSION], expected_count=1)

    with pytest.raises(ContractValidationError, match="L2-normalized"):
        validate_embedding_vectors([[1.0] * EXPECTED_EMBEDDING_DIMENSION], expected_count=1)


def test_invalid_inputs_overlength_and_provider_errors() -> None:
    provider = SentenceTransformersProvider(
        max_seq_length=5,
        model_loader=lambda *a: _FakeModel(max_tokens=5),
    )
    cfg = EmbeddingConfig()

    with pytest.raises(ContractValidationError, match="non-empty"):
        provider.embed_texts(["valid", "   "], cfg)

    with pytest.raises(ContractValidationError, match="non-empty"):
        provider.embed_texts([123], cfg)  # type: ignore[list-item]

    with pytest.raises(ContractValidationError, match="list of strings"):
        provider.embed_texts(None, cfg)  # type: ignore[arg-type]

    with pytest.raises(ContractValidationError, match="non-empty"):
        provider.embed_query("", cfg)

    with pytest.raises(ContractValidationError, match="silent truncation"):
        provider.embed_texts(["one two three four five six"], cfg)

    def _missing_loader(*args: Any) -> Any:
        raise ProviderUnavailableError("embedding_model", "Local model missing")

    missing = SentenceTransformersProvider(model_loader=_missing_loader)
    with pytest.raises(ProviderUnavailableError, match="Local model missing"):
        missing.embed_texts(["hello"], cfg)

    crashing = SentenceTransformersProvider(model_loader=lambda *a: _FakeModel(fail_encode=True))
    with pytest.raises(ProviderUnavailableError, match="inference failed"):
        crashing.embed_texts(["hello"], cfg)


def test_orchestrator_ingestion_integration_and_empty_document() -> None:
    class _StubExtractor:
        def __init__(self, empty: bool = False) -> None:
            self.empty = empty

        def extract_pages(self, pdf_path: Path, document_id: str, document_version: int) -> list[PageExtraction]:
            txt = "" if self.empty else "Sample evidence text."
            return [
                PageExtraction(
                    document_id=document_id,
                    document_version=document_version,
                    page_number=1,
                    raw_text=txt,
                    normalized_text=txt,
                    extractor_name="stub",
                    extractor_version="0.0.0",
                    is_empty_text=self.empty,
                    suspected_scanned=False,
                )
            ]

    class _IdentityNormalizer:
        def normalize_page(self, page: PageExtraction) -> PageExtraction:
            return page

    class _StubChunker:
        def chunk_pages(self, pages: list[PageExtraction], config: ChunkingConfig) -> list[TextChunk]:
            if pages[0].is_empty_text:
                return []
            return [
                TextChunk(
                    chunk_id="chk_d1_v1_p1_0",
                    document_id=pages[0].document_id,
                    document_version=pages[0].document_version,
                    page_number=1,
                    chunk_index=0,
                    text=pages[0].normalized_text,
                    token_count=3,
                    tokenizer_id=config.tokenizer_id,
                    chunking_config_id=config.chunking_config_id,
                    char_start=0,
                    char_end=len(pages[0].normalized_text),
                )
            ]

    fake_provider = SentenceTransformersProvider(model_loader=lambda *a: _FakeModel())
    empty_orch = IntelligenceOrchestrator(
        extractor=_StubExtractor(empty=True),
        normalizer=_IdentityNormalizer(),
        chunker=_StubChunker(),
        embedder=fake_provider,
    )
    pages, chunks, embs = empty_orch.ingest_document(Path("empty.pdf"), "d1", 1)
    assert len(pages) == 1 and chunks == [] and embs == []
    assert fake_provider.model_loaded is False

    orch = IntelligenceOrchestrator(
        extractor=_StubExtractor(empty=False),
        normalizer=_IdentityNormalizer(),
        chunker=_StubChunker(),
        embedder=fake_provider,
    )
    pages, chunks, embs = orch.ingest_document(Path("sample.pdf"), "d1", 1)
    assert len(chunks) == 1 and len(embs) == 1
    assert len(embs[0]) == EXPECTED_EMBEDDING_DIMENSION

    class _BadCountEmbedder:
        def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
            return []

    bad_orch = IntelligenceOrchestrator(
        extractor=_StubExtractor(empty=False),
        normalizer=_IdentityNormalizer(),
        chunker=_StubChunker(),
        embedder=_BadCountEmbedder(),
    )
    with pytest.raises(ContractValidationError, match="count mismatch"):
        bad_orch.ingest_document(Path("sample.pdf"), "d1", 1)


def test_artifact_checksum_enforcement_rejects_missing_or_corrupted_files(tmp_path: Path) -> None:
    from intelligence.embeddings.provisioning import (
        PINNED_ARTIFACT_SHA256,
        REQUIRED_MODEL_FILES,
        verify_artifact_checksums,
    )

    with pytest.raises(ProviderUnavailableError, match="missing"):
        verify_artifact_checksums(tmp_path)

    for rel in REQUIRED_MODEL_FILES:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"corrupted bytes")

    with pytest.raises(ProviderUnavailableError, match="checksum mismatch"):
        verify_artifact_checksums(tmp_path, expected_checksums=PINNED_ARTIFACT_SHA256)
