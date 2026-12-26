"""P7-I1 lightweight integration smoke tests for platform handoff readiness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from intelligence.abstention import ConservativeSelectiveAnswerer
from intelligence.citations.evidence_ids import build_evidence_reference
from intelligence.citations.resolver import DeterministicCitationResolver
from intelligence.config.settings import (
    EmbeddingConfig,
    IntelligenceConfig,
    ModelProviderConfig,
)
from intelligence.pipeline.contracts import (
    AnswerResponse,
    GeneratedClaim,
    PageExtraction,
    QuestionProcessingOptions,
    QuestionRequest,
    RetrievedEvidence,
    TextChunk,
)
from intelligence.pipeline.errors import InvalidEvidenceReferenceError, ProviderUnavailableError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
from intelligence.retrieval.fusion.rrf_retriever import RRFHybridRetriever
from intelligence.verification.claim_extractor import AtomicClaimExtractor
from intelligence.verification.nli_provider import NLIScore
from intelligence.verification.nli_verifier import NLIEvidenceVerifier

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMAS_DIR = _REPO_ROOT / "contracts" / "schemas"
_ANSWER_SCHEMA_PATH = _SCHEMAS_DIR / "answer_response.v1.schema.json"


def _make_page_and_chunk(
    *,
    document_id: str,
    document_version: int,
    text: str,
    page_number: int = 1,
    chunk_index: int = 0,
) -> tuple[PageExtraction, TextChunk]:
    page = PageExtraction(
        document_id=document_id,
        document_version=document_version,
        page_number=page_number,
        raw_text=text,
        normalized_text=text,
        extractor_name="pymupdf",
        extractor_version="1.28.2",
        is_empty_text=False,
        suspected_scanned=False,
        char_count=len(text),
    )
    chunk = TextChunk(
        chunk_id=f"{document_id}:v{document_version}:p{page_number}:c{chunk_index}",
        document_id=document_id,
        document_version=document_version,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=max(1, len(text.split())),
        tokenizer_id="sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        chunking_config_id="minilm_200_30_v1",
    )
    return page, chunk


class _DeterministicEmbedder:
    def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
        vectors: list[list[float]] = []
        for idx, _ in enumerate(texts):
            vec = [0.0] * 384
            vec[idx % 384] = 1.0
            vectors.append(vec)
        return vectors


class _InMemoryAuthorizedDenseStore:
    def __init__(self) -> None:
        self._records: list[tuple[str, TextChunk, list[float]]] = []

    def add_chunks(
        self, workspace_id: str, chunks: list[TextChunk], vectors: list[list[float]]
    ) -> int:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._records.append((workspace_id, chunk, vec))
        return len(chunks)

    def search_authorized(
        self,
        query_vector: list[float],
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope,
        requested_document_ids: list[str] | None = None,
    ) -> list[tuple[TextChunk, float]]:
        allowed_docs = authorization_scope.narrow_document_ids(requested_document_ids)
        hits: list[tuple[TextChunk, float]] = []
        for ws_id, chunk, _ in self._records:
            if authorization_scope.is_chunk_authorized(
                ws_id, chunk.document_id, chunk.document_version, allowed_docs
            ):
                hits.append((chunk, 0.92))
        return hits[:top_k]


class _InMemoryAuthorizedSparseRetriever:
    def __init__(self, records: list[tuple[str, TextChunk]]) -> None:
        self._records = records

    def retrieve_authorized(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope | None,
        requested_document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError("Missing retrieval authorization scope.")
        allowed = authorization_scope.narrow_document_ids(requested_document_ids)
        hits: list[RetrievedEvidence] = []
        for ws_id, chunk in self._records:
            if authorization_scope.is_chunk_authorized(
                ws_id, chunk.document_id, chunk.document_version, allowed
            ):
                hits.append(
                    RetrievedEvidence(
                        query_id=query_id,
                        retrieval_config_id="bm25_v1",
                        evidence=build_evidence_reference(query_id, chunk),
                        retrieval_method="sparse",
                        score=3.5,
                        score_semantics="bm25_unbounded_higher_is_better",
                        rank=len(hits) + 1,
                    )
                )
        return hits[:top_k]


class _StubGenerator:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def generate_claims(
        self,
        question_text: str,
        evidence: list[RetrievedEvidence],
        config: ModelProviderConfig,
    ) -> tuple[str, list[GeneratedClaim]]:
        if self.should_fail:
            raise ProviderUnavailableError("ollama", "Local Ollama service unreachable.")
        target_ev = evidence[0].evidence
        return (
            "The battery capacity is 50 kWh.",
            [
                GeneratedClaim(
                    claim_id="claim_1",
                    claim_text="The battery capacity is 50 kWh.",
                    cited_evidence_ids=[target_ev.evidence_id],
                )
            ],
        )


class _StubNLIProvider:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def score_batch(
        self, pairs: list[tuple[str, str]], *, batch_size: int = 16
    ) -> list[NLIScore]:
        if self.should_fail:
            raise ProviderUnavailableError("nli_verifier", "NLI model failed.")
        return [
            NLIScore(
                contradiction_prob=0.01,
                entailment_prob=0.96,
                neutral_prob=0.03,
                raw_logits=(0.0, 4.0, 0.0),
                predicted_label="entailment",
            )
            for _ in pairs
        ]


def test_canonical_page_and_chunk_json_roundtrip_and_embedding() -> None:
    page, chunk = _make_page_and_chunk(
        document_id="doc_1",
        document_version=1,
        text="The battery capacity is 50 kWh.",
    )
    page_rt = PageExtraction.model_validate_json(page.model_dump_json())
    chunk_rt = TextChunk.model_validate_json(chunk.model_dump_json())
    assert page_rt == page
    assert chunk_rt == chunk

    embedder = _DeterministicEmbedder()
    vectors = embedder.embed_texts([chunk_rt.text], EmbeddingConfig())
    assert len(vectors) == 1
    assert len(vectors[0]) == 384


def test_authorized_retrieval_version_isolation_and_hybrid_fusion() -> None:
    _, chunk_v1 = _make_page_and_chunk(
        document_id="doc_1",
        document_version=1,
        text="The old battery capacity was 40 kWh.",
    )
    _, chunk_v2 = _make_page_and_chunk(
        document_id="doc_1",
        document_version=2,
        text="The battery capacity is 50 kWh.",
    )
    _, chunk_other_ws = _make_page_and_chunk(
        document_id="doc_secret",
        document_version=1,
        text="Confidential secret document.",
    )

    embedder = _DeterministicEmbedder()
    dense_store = _InMemoryAuthorizedDenseStore()
    dense_store.add_chunks(
        "ws_alpha",
        [chunk_v1, chunk_v2],
        embedder.embed_texts([chunk_v1.text, chunk_v2.text], EmbeddingConfig()),
    )
    dense_store.add_chunks(
        "ws_beta",
        [chunk_other_ws],
        embedder.embed_texts([chunk_other_ws.text], EmbeddingConfig()),
    )

    dense_retriever = FaissDenseRetriever(dense_store, embedder)
    sparse_retriever = _InMemoryAuthorizedSparseRetriever(
        [("ws_alpha", chunk_v1), ("ws_alpha", chunk_v2), ("ws_beta", chunk_other_ws)]
    )
    hybrid = RRFHybridRetriever(dense_retriever, sparse_retriever)

    scope = RetrievalAuthorizationScope(
        workspace_id="ws_alpha",
        authorized_document_ids=frozenset({"doc_1"}),
        expected_document_versions={"doc_1": 2},
    )

    # None scope must fail closed
    with pytest.raises(InvalidEvidenceReferenceError):
        dense_retriever.retrieve_authorized("q_1", "battery capacity", 5, authorization_scope=None)

    # Client requesting unauthorized doc_secret narrows to empty without leaking ws_beta
    assert (
        dense_retriever.retrieve_authorized(
            "q_1",
            "battery capacity",
            5,
            authorization_scope=scope,
            requested_document_ids=["doc_secret"],
        )
        == []
    )

    # Authorized hybrid retrieval returns only doc_1 v2 (excludes stale v1 and ws_beta)
    fused_hits = hybrid.retrieve_authorized(
        "q_1", "battery capacity", 5, authorization_scope=scope
    )
    assert len(fused_hits) == 1
    assert fused_hits[0].evidence.document_id == "doc_1"
    assert fused_hits[0].evidence.document_version == 2


def test_end_to_end_verified_qa_and_canonical_answer_schema() -> None:
    _, chunk = _make_page_and_chunk(
        document_id="doc_1",
        document_version=2,
        text="The battery capacity is 50 kWh.",
    )
    embedder = _DeterministicEmbedder()
    dense_store = _InMemoryAuthorizedDenseStore()
    dense_store.add_chunks(
        "ws_alpha", [chunk], embedder.embed_texts([chunk.text], EmbeddingConfig())
    )
    dense_retriever = FaissDenseRetriever(dense_store, embedder)

    orch = IntelligenceOrchestrator(
        config=IntelligenceConfig(),
        embedder=embedder,
        retriever=dense_retriever,
        generator=_StubGenerator(),
        verifier=NLIEvidenceVerifier(
            nli_provider=_StubNLIProvider(),
            relevance_embedder=embedder,
        ),
        citation_resolver=DeterministicCitationResolver(),
        selective_answerer=ConservativeSelectiveAnswerer(),
        claim_extractor=AtomicClaimExtractor(),
    )

    request = QuestionRequest(
        query_id="q_smoke_1",
        workspace_id="ws_alpha",
        question_text="What is the battery capacity?",
        privacy_mode="local_private",
        processing_options=QuestionProcessingOptions(top_k=3),
    )

    # Unbound answer_question() fails closed
    with pytest.raises(InvalidEvidenceReferenceError):
        orch.answer_question(request)

    scope = RetrievalAuthorizationScope(
        workspace_id="ws_alpha",
        authorized_document_ids=frozenset({"doc_1"}),
        expected_document_versions={"doc_1": 2},
    )
    response = orch.answer_question_authorized(request, authorization_scope=scope)
    assert isinstance(response, AnswerResponse)
    assert response.answer_outcome == "answered"
    assert response.abstained is False
    assert len(response.retained_claims) == 1
    assert len(response.citations) == 1

    # Validate against canonical JSON Schema
    resources = []
    schemas = {}
    for path in sorted(_SCHEMAS_DIR.glob("*.json")):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        schemas[path.name] = loaded
        resources.append((loaded["$id"], Resource.from_contents(loaded)))
    validator = Draft202012Validator(
        schemas["answer_response.v1.schema.json"],
        registry=Registry().with_resources(resources),
    )
    validator.validate(response.model_dump(mode="json"))


def test_provider_failure_propagates_explicitly() -> None:
    _, chunk = _make_page_and_chunk(
        document_id="doc_1",
        document_version=1,
        text="The battery capacity is 50 kWh.",
    )
    embedder = _DeterministicEmbedder()
    dense_store = _InMemoryAuthorizedDenseStore()
    dense_store.add_chunks(
        "ws_alpha", [chunk], embedder.embed_texts([chunk.text], EmbeddingConfig())
    )
    dense_retriever = FaissDenseRetriever(dense_store, embedder)

    orch = IntelligenceOrchestrator(
        config=IntelligenceConfig(),
        embedder=embedder,
        retriever=dense_retriever,
        generator=_StubGenerator(should_fail=True),
        verifier=NLIEvidenceVerifier(
            nli_provider=_StubNLIProvider(),
            relevance_embedder=embedder,
        ),
        citation_resolver=DeterministicCitationResolver(),
        selective_answerer=ConservativeSelectiveAnswerer(),
        claim_extractor=AtomicClaimExtractor(),
    )

    request = QuestionRequest(
        query_id="q_fail_1",
        workspace_id="ws_alpha",
        question_text="What is the battery capacity?",
        privacy_mode="local_private",
    )
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_alpha",
        authorized_document_ids=frozenset({"doc_1"}),
        expected_document_versions={"doc_1": 1},
    )

    with pytest.raises(ProviderUnavailableError):
        orch.answer_question_authorized(request, authorization_scope=scope)
