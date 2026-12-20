"""Real FAISS IndexFlatIP and offline PDF-to-retrieval tests."""

import json
import math
import socket
from pathlib import Path

import fitz
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from intelligence.chunking.token_chunker import MiniLMTokenChunker
from intelligence.config.settings import EmbeddingConfig, RetrievalConfig
from intelligence.embeddings import (
    EXPECTED_EMBEDDING_DIMENSION,
    PINNED_MODEL_REVISION,
    SentenceTransformersProvider,
)
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.contracts import TextChunk
from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from intelligence.retrieval.dense import (
    FaissDenseRetriever,
    FaissVectorStore,
    RetrievalAuthorizationScope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "contracts" / "schemas"
RETRIEVED_EVIDENCE_SCHEMA = json.loads(
    (SCHEMA_DIR / "retrieved_evidence.v1.schema.json").read_text(encoding="utf-8")
)
_SCHEMA_REGISTRY = Registry().with_resources(
    (
        schema["$id"],
        Resource.from_contents(schema),
    )
    for schema_path in sorted(SCHEMA_DIR.glob("*.json"))
    for schema in [json.loads(schema_path.read_text(encoding="utf-8"))]
    if "$id" in schema
)
_EVIDENCE_VALIDATOR = Draft202012Validator(
    RETRIEVED_EVIDENCE_SCHEMA, registry=_SCHEMA_REGISTRY
)


def _unit_vec(index: int, dim: int = EXPECTED_EMBEDDING_DIMENSION) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_normalized_vec(weights: dict[int, float], dim: int = EXPECTED_EMBEDDING_DIMENSION) -> list[float]:
    arr = np.zeros(dim, dtype=np.float32)
    for idx, val in weights.items():
        arr[idx] = val
    norm = float(np.linalg.norm(arr))
    assert norm > 0.0
    return (arr / norm).tolist()


def _make_chunk(
    *,
    document_id: str = "doc_1",
    document_version: int = 1,
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Sample evidence chunk.",
) -> TextChunk:
    chunk_id = f"{document_id}:v{document_version}:p{page_number}:c{chunk_index}"
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_version=document_version,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=5,
        tokenizer_id="test_tok",
        chunking_config_id="test_cfg",
    )


def _create_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    doc.save(path)
    doc.close()
    return path


def test_faiss_store_exact_ranking_and_cosine_equivalence() -> None:
    store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
    assert store.dimension == 384
    assert store.count == 0
    assert store.index_ntotal == 0

    c1 = _make_chunk(document_id="doc_1", chunk_index=0, text="Orthogonal vector")
    c2 = _make_chunk(document_id="doc_1", chunk_index=1, text="Exact match vector")
    c3 = _make_chunk(document_id="doc_1", chunk_index=2, text="Partial match vector")

    v1 = _unit_vec(1)
    v2 = _unit_vec(0)
    v3 = _make_normalized_vec({0: 0.6, 1: 0.8})

    added = store.add_chunks("ws_1", [c1, c2, c3], [v1, v2, v3])
    assert added == 3
    assert store.count == 3
    assert store.index_ntotal == 3

    query_vec = _unit_vec(0)
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1"}),
    )
    hits = store.search_authorized(query_vec, top_k=10, authorization_scope=scope)
    assert [chunk.chunk_id for chunk, _ in hits] == [c2.chunk_id, c3.chunk_id, c1.chunk_id]

    # Inner product of L2-normalized vectors equals cosine similarity.
    assert hits[0][1] == pytest.approx(1.0, abs=1e-6)
    expected_cosine_c3 = float(np.dot(np.asarray(query_vec), np.asarray(v3)))
    assert hits[1][1] == pytest.approx(expected_cosine_c3, abs=1e-5)
    assert hits[2][1] == pytest.approx(0.0, abs=1e-6)


def test_faiss_store_rejects_malformed_vectors_and_duplicates_atomically() -> None:
    store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
    c_valid = _make_chunk(document_id="doc_1", chunk_index=0)
    assert store.add_chunks("ws_1", [c_valid], [_unit_vec(0)]) == 1

    # Wrong dimension
    with pytest.raises(ContractValidationError):
        store.add_chunks(
            "ws_1",
            [_make_chunk(document_id="doc_1", chunk_index=1)],
            [[1.0] * 383],
        )
    assert store.count == 1 and store.index_ntotal == 1

    # NaN / Inf
    bad_nan = _unit_vec(0)
    bad_nan[5] = math.nan
    with pytest.raises(ContractValidationError):
        store.add_chunks("ws_1", [_make_chunk(document_id="doc_1", chunk_index=2)], [bad_nan])
    assert store.count == 1 and store.index_ntotal == 1

    bad_inf = _unit_vec(0)
    bad_inf[5] = math.inf
    with pytest.raises(ContractValidationError):
        store.add_chunks("ws_1", [_make_chunk(document_id="doc_1", chunk_index=3)], [bad_inf])
    assert store.count == 1 and store.index_ntotal == 1

    # Non-normalized vector
    non_norm = [2.0] + [0.0] * 383
    with pytest.raises(ContractValidationError):
        store.add_chunks("ws_1", [_make_chunk(document_id="doc_1", chunk_index=4)], [non_norm])
    assert store.count == 1 and store.index_ntotal == 1

    # Duplicate chunk_id across batch (new chunk + existing chunk -> zero partial mutation)
    c_new = _make_chunk(document_id="doc_1", chunk_index=5)
    with pytest.raises(ContractValidationError, match="Duplicate chunk_id"):
        store.add_chunks("ws_1", [c_new, c_valid], [_unit_vec(1), _unit_vec(2)])
    assert store.count == 1 and store.index_ntotal == 1

    # Empty collection is a safe no-op
    assert store.add_chunks("ws_1", [], []) == 0
    assert store.count == 1 and store.index_ntotal == 1


def test_faiss_store_empty_index_tie_breaking_and_scope_isolation() -> None:
    store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_allowed"}),
        expected_document_versions={"doc_allowed": 2},
    )
    # Empty index returns []
    assert store.search_authorized(_unit_vec(0), top_k=5, authorization_scope=scope) == []

    with pytest.raises(ContractValidationError, match="top_k"):
        store.search_authorized(_unit_vec(0), top_k=0, authorization_scope=scope)

    # 5 unauthorized/stale/other-workspace chunks with score ~1.0,
    # 2 authorized chunks with score ~0.5: global top-k=2 would miss them,
    # but scope-constrained search MUST return the 2 authorized chunks.
    unauth_high = [
        ("ws_1", _make_chunk(document_id="doc_secret", document_version=1, chunk_index=i), _unit_vec(0))
        for i in range(3)
    ]
    stale_ver = [
        ("ws_1", _make_chunk(document_id="doc_allowed", document_version=1, chunk_index=0), _unit_vec(0))
    ]
    other_ws = [
        ("ws_other", _make_chunk(document_id="doc_allowed", document_version=2, chunk_index=9), _unit_vec(0))
    ]
    # Note: chunk_ids must be globally unique in store
    other_ws_chunk = _make_chunk(document_id="doc_other_ws_only", document_version=2, chunk_index=0)
    other_ws = [("ws_other", other_ws_chunk, _unit_vec(0))]

    auth_tie_b = _make_chunk(document_id="doc_allowed", document_version=2, page_number=2, chunk_index=0)
    auth_tie_a = _make_chunk(document_id="doc_allowed", document_version=2, page_number=1, chunk_index=0)
    half_vec = _make_normalized_vec({0: 0.5, 1: math.sqrt(0.75)})

    for ws, chunk, vec in unauth_high + stale_ver + other_ws:
        store.add_chunks(ws, [chunk], [vec])
    # Insert page 2 before page 1 with identical vectors to test deterministic tie-breaking
    store.add_chunks("ws_1", [auth_tie_b, auth_tie_a], [half_vec, half_vec])

    hits = store.search_authorized(_unit_vec(0), top_k=2, authorization_scope=scope)
    assert [c.chunk_id for c, _ in hits] == [auth_tie_a.chunk_id, auth_tie_b.chunk_id]

    # Empty authorized scope returns []
    empty_scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset(),
    )
    assert store.search_authorized(_unit_vec(0), top_k=5, authorization_scope=empty_scope) == []


def test_real_end_to_end_pdf_to_faiss_dense_retrieval_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_solar_v1 = _create_pdf(
        tmp_path / "solar_v1.pdf",
        ["Legacy draft: older solar panels achieved ten percent efficiency in early trials."],
    )
    pdf_solar_v2 = _create_pdf(
        tmp_path / "solar_v2.pdf",
        [
            "Solar photovoltaic cells convert sunlight directly into electrical energy using silicon semiconductors.",
            "Lithium iron phosphate battery storage stabilizes evening grid demand after sunset.",
        ],
    )
    pdf_medical = _create_pdf(
        tmp_path / "medical.pdf",
        [
            "Cardiac electrophysiology studies measure electrical conduction pathways inside heart tissue.",
        ],
    )

    orchestrator = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(local_files_only=True),
    )

    _, chunks_v1 = orchestrator.extract_and_chunk_document(
        pdf_path=pdf_solar_v1, document_id="doc_solar", document_version=1
    )
    _, chunks_v2 = orchestrator.extract_and_chunk_document(
        pdf_path=pdf_solar_v2, document_id="doc_solar", document_version=2
    )
    _, chunks_med = orchestrator.extract_and_chunk_document(
        pdf_path=pdf_medical, document_id="doc_medical", document_version=1
    )

    all_chunks = chunks_v1 + chunks_v2 + chunks_med
    assert len(all_chunks) >= 4

    # Block outbound network connections during embedding + retrieval to verify offline execution.
    def _block_network(*args, **kwargs):
        raise AssertionError("Outbound network access is forbidden during local-private retrieval")

    monkeypatch.setattr(socket, "create_connection", _block_network)

    embedder = SentenceTransformersProvider(
        revision=PINNED_MODEL_REVISION,
        local_files_only=True,
    )
    emb_config = EmbeddingConfig(device="cpu", batch_size=8, normalize_embeddings=True)
    vectors = embedder.embed_texts([c.text for c in all_chunks], emb_config)

    store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
    assert store.add_chunks("ws_research", all_chunks, vectors) == len(all_chunks)

    retriever = FaissDenseRetriever(
        vector_store=store,
        embedder=embedder,
        embedding_config=emb_config,
        retrieval_config=RetrievalConfig(retrieval_config_id="dense_top5_v1", top_k=5),
    )

    # Missing scope fails closed
    with pytest.raises(InvalidEvidenceReferenceError):
        retriever.retrieve("q_fail", "How do solar panels generate electricity?", top_k=3)

    # Authorized scope: only doc_solar v2 (excludes doc_medical and stale doc_solar v1)
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_research",
        authorized_document_ids=frozenset({"doc_solar"}),
        expected_document_versions={"doc_solar": 2},
    )
    results = retriever.retrieve_authorized(
        query_id="q_solar_1",
        query_text="How do silicon photovoltaic cells convert sunlight into electricity?",
        top_k=3,
        authorization_scope=scope,
    )

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].evidence.document_id == "doc_solar"
    assert results[0].evidence.document_version == 2
    assert results[0].evidence.page_number == 1
    assert "photovoltaic" in results[0].evidence.original_text.lower()
    assert results[0].score > results[1].score

    for item in results:
        assert item.evidence.document_id == "doc_solar"
        assert item.evidence.document_version == 2
        _EVIDENCE_VALIDATOR.validate(item.model_dump(mode="json", exclude_none=True))
