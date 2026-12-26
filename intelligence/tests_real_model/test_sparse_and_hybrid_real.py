"""Real BM25 sparse retrieval and FAISS+BM25 RRF hybrid retrieval tests."""

import json
import socket
from pathlib import Path

import fitz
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
from intelligence.pipeline.errors import InvalidEvidenceReferenceError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from intelligence.retrieval.dense import (
    FaissDenseRetriever,
    FaissVectorStore,
    RetrievalAuthorizationScope,
)
from intelligence.retrieval.fusion import RRFHybridRetriever
from intelligence.retrieval.sparse import BM25SparseRetriever, BM25SparseStore

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "contracts" / "schemas"
RETRIEVED_EVIDENCE_SCHEMA = json.loads(
    (SCHEMA_DIR / "retrieved_evidence.v1.schema.json").read_text(encoding="utf-8")
)
_SCHEMA_REGISTRY = Registry().with_resources(
    (schema["$id"], Resource.from_contents(schema))
    for schema_path in sorted(SCHEMA_DIR.glob("*.json"))
    for schema in [json.loads(schema_path.read_text(encoding="utf-8"))]
    if "$id" in schema
)
_EVIDENCE_VALIDATOR = Draft202012Validator(
    RETRIEVED_EVIDENCE_SCHEMA, registry=_SCHEMA_REGISTRY
)


def _make_chunk(
    *,
    document_id: str = "doc_1",
    document_version: int = 1,
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Sample text",
) -> TextChunk:
    return TextChunk(
        chunk_id=f"{document_id}:v{document_version}:p{page_number}:c{chunk_index}",
        document_id=document_id,
        document_version=document_version,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=4,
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


def test_real_bm25_exact_terms_identifiers_unicode_and_isolation() -> None:
    store = BM25SparseStore()
    empty_scope = RetrievalAuthorizationScope(
        workspace_id="ws_1", authorized_document_ids=frozenset()
    )
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_tech", "doc_unicode"}),
        expected_document_versions={"doc_tech": 2},
    )

    # Empty corpus
    assert store.search_authorized("Zirconium-93", top_k=5, authorization_scope=scope) == []

    c_v1 = _make_chunk(
        document_id="doc_tech",
        document_version=1,
        chunk_index=0,
        text="Legacy draft CVE-2024-8812 threshold was 41.00%.",
    )
    c_v2_a = _make_chunk(
        document_id="doc_tech",
        document_version=2,
        page_number=1,
        chunk_index=0,
        text="Patch advisory CVE-2024-8812 requires Zirconium-93 shielding at 47.82% purity.",
    )
    c_v2_b = _make_chunk(
        document_id="doc_tech",
        document_version=2,
        page_number=2,
        chunk_index=0,
        text="General maintenance schedule for cooling pumps and pressure valves.",
    )
    c_uni = _make_chunk(
        document_id="doc_unicode",
        document_version=1,
        chunk_index=0,
        text="Biochemical α-helix folding measured in café samples (தமிழ் ஆய்வு).",
    )
    c_secret = _make_chunk(
        document_id="doc_secret",
        document_version=1,
        chunk_index=0,
        text="Confidential CVE-2024-8812 Zirconium-93 47.82% internal audit.",
    )
    c_other_ws = _make_chunk(
        document_id="doc_other_ws",
        document_version=1,
        chunk_index=0,
        text="Other workspace CVE-2024-8812 Zirconium-93 47.82%.",
    )

    store.add_chunks("ws_1", [c_v1, c_v2_a, c_v2_b, c_uni, c_secret])
    store.add_chunks("ws_other", [c_other_ws])

    retriever = BM25SparseRetriever(sparse_store=store)

    # Exact identifier + rare term + number
    hits = retriever.retrieve_authorized(
        query_id="q_id",
        query_text="CVE-2024-8812 Zirconium-93 47.82%",
        top_k=5,
        authorization_scope=scope,
    )
    assert len(hits) == 1
    assert hits[0].evidence.chunk_id == c_v2_a.chunk_id
    assert hits[0].evidence.document_version == 2
    assert hits[0].retrieval_method == "sparse"
    assert hits[0].score_semantics == "bm25_unbounded_higher_is_better"

    # Unicode query
    uni_hits = retriever.retrieve_authorized(
        query_id="q_uni",
        query_text="α-helix தமிழ்",
        top_k=5,
        authorization_scope=scope,
    )
    assert [h.evidence.chunk_id for h in uni_hits] == [c_uni.chunk_id]

    # Query with no matching terms in authorized corpus
    assert (
        retriever.retrieve_authorized(
            query_id="q_none",
            query_text="quantum chromodynamics",
            top_k=5,
            authorization_scope=scope,
        )
        == []
    )
    assert (
        retriever.retrieve_authorized(
            query_id="q_empty",
            query_text="CVE-2024-8812",
            top_k=5,
            authorization_scope=empty_scope,
        )
        == []
    )


def test_real_pdf_to_dense_sparse_and_hybrid_rrf_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_reactor_v1 = _create_pdf(
        tmp_path / "reactor_v1.pdf",
        ["Obsolete version 1 specification for protocol XR-409B coolant loop."],
    )
    pdf_reactor_v2 = _create_pdf(
        tmp_path / "reactor_v2.pdf",
        [
            "Protocol XR-409B specifies boron-10 neutron absorbers for thermal stability.",
            "Emergency shutdown drops control rods within 1.45 seconds upon overpressure.",
        ],
    )
    pdf_biology = _create_pdf(
        tmp_path / "biology.pdf",
        [
            "Mitochondrial ATP synthase converts proton gradients into cellular chemical energy.",
            "Chlorophyll pigments absorb red and blue wavelengths during photosynthesis.",
        ],
    )
    pdf_secret = _create_pdf(
        tmp_path / "secret.pdf",
        [
            "Unauthorized secret memo about protocol XR-409B and mitochondrial ATP synthesis.",
        ],
    )

    orch = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(local_files_only=True),
    )

    _, chunks_r1 = orch.extract_and_chunk_document(pdf_reactor_v1, "doc_reactor", 1)
    _, chunks_r2 = orch.extract_and_chunk_document(pdf_reactor_v2, "doc_reactor", 2)
    _, chunks_bio = orch.extract_and_chunk_document(pdf_biology, "doc_biology", 1)
    _, chunks_sec = orch.extract_and_chunk_document(pdf_secret, "doc_secret", 1)

    auth_docs = chunks_r1 + chunks_r2 + chunks_bio

    def _block_network(*args, **kwargs):
        raise AssertionError("Outbound network access forbidden in offline retrieval test")

    monkeypatch.setattr(socket, "create_connection", _block_network)

    embedder = SentenceTransformersProvider(
        revision=PINNED_MODEL_REVISION,
        local_files_only=True,
    )
    emb_cfg = EmbeddingConfig(device="cpu", batch_size=8, normalize_embeddings=True)

    all_ws_chunks = auth_docs + chunks_sec
    vectors = embedder.embed_texts([c.text for c in all_ws_chunks], emb_cfg)

    faiss_store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
    faiss_store.add_chunks("ws_lab", all_ws_chunks, vectors)

    bm25_store = BM25SparseStore()
    bm25_store.add_chunks("ws_lab", all_ws_chunks)

    dense = FaissDenseRetriever(
        vector_store=faiss_store,
        embedder=embedder,
        embedding_config=emb_cfg,
        retrieval_config=RetrievalConfig(retrieval_config_id="dense_top5_v1", method="dense", top_k=5),
    )
    sparse = BM25SparseRetriever(
        sparse_store=bm25_store,
        retrieval_config=RetrievalConfig(retrieval_config_id="sparse_top5_v1", method="sparse", top_k=5),
    )
    hybrid = RRFHybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse,
        retrieval_config=RetrievalConfig(
            retrieval_config_id="hybrid_rrf_top5_v1", method="hybrid_rrf", top_k=5, rrf_k=60
        ),
        dense_candidate_k=10,
        sparse_candidate_k=10,
    )

    scope = RetrievalAuthorizationScope(
        workspace_id="ws_lab",
        authorized_document_ids=frozenset({"doc_reactor", "doc_biology"}),
        expected_document_versions={"doc_reactor": 2, "doc_biology": 1},
    )

    # Missing scope fails closed across all modes
    with pytest.raises(InvalidEvidenceReferenceError):
        dense.retrieve("q_fail", "XR-409B", top_k=3)
    with pytest.raises(InvalidEvidenceReferenceError):
        sparse.retrieve("q_fail", "XR-409B", top_k=3)
    with pytest.raises(InvalidEvidenceReferenceError):
        hybrid.retrieve_authorized("q_fail", "XR-409B", top_k=3, authorization_scope=None)

    # Query 1: exact identifier + technical term
    q_id = "q_reactor_id"
    q_text = "What does protocol XR-409B use for thermal stability?"
    d_hits = dense.retrieve_authorized(q_id, q_text, top_k=3, authorization_scope=scope)
    s_hits = sparse.retrieve_authorized(q_id, q_text, top_k=3, authorization_scope=scope)
    h_hits = hybrid.retrieve_authorized(q_id, q_text, top_k=3, authorization_scope=scope)

    for mode_hits in (d_hits, s_hits, h_hits):
        assert len(mode_hits) >= 1
        assert mode_hits[0].evidence.document_id == "doc_reactor"
        assert mode_hits[0].evidence.document_version == 2
        assert mode_hits[0].evidence.page_number == 1
        assert "XR-409B" in mode_hits[0].evidence.original_text
        for item in mode_hits:
            assert item.evidence.document_id != "doc_secret"
            assert not (
                item.evidence.document_id == "doc_reactor" and item.evidence.document_version == 1
            )
            _EVIDENCE_VALIDATOR.validate(item.model_dump(mode="json", exclude_none=True))

    # Query 2: semantic paraphrase (no exact keyword overlap with "ATP synthase" or "proton")
    q2_id = "q_bio_para"
    q2_text = "How do cells generate chemical fuel inside mitochondria?"
    h2_hits = hybrid.retrieve_authorized(q2_id, q2_text, top_k=3, authorization_scope=scope)
    assert len(h2_hits) >= 1
    assert h2_hits[0].evidence.document_id == "doc_biology"
    assert h2_hits[0].evidence.page_number == 1
