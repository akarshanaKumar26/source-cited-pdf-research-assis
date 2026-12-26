"""Lightweight unit tests for dense retrieval authorization and FaissDenseRetriever."""

import pytest

from intelligence.config.settings import EmbeddingConfig, RetrievalConfig
from intelligence.pipeline.contracts import TextChunk
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    ProviderUnavailableError,
)
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever


def _make_chunk(
    *,
    document_id: str = "doc_1",
    document_version: int = 1,
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Evidence-verified retrieval preserves citations.",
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
        token_count=8,
        tokenizer_id="test_tok",
        chunking_config_id="test_cfg",
    )


class _StubEmbedder:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.should_fail:
            raise ProviderUnavailableError("sentence_transformers", "Simulated embedder outage")
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _StubStore:
    def __init__(self, hits: list[tuple[TextChunk, float]] | None = None) -> None:
        self.hits = hits or []
        self.search_calls: int = 0

    def search_authorized(
        self,
        query_vector: list[float],
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope,
        requested_document_ids: list[str] | None = None,
    ) -> list[tuple[TextChunk, float]]:
        self.search_calls += 1
        allowed = authorization_scope.narrow_document_ids(requested_document_ids)
        return [
            (chunk, score)
            for chunk, score in self.hits
            if authorization_scope.is_chunk_authorized(
                workspace_id=authorization_scope.workspace_id,
                document_id=chunk.document_id,
                document_version=chunk.document_version,
                allowed_doc_ids=allowed,
            )
        ][:top_k]


def test_authorization_scope_narrowing_and_checks() -> None:
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1", "doc_2"}),
        expected_document_versions={"doc_1": 2},
    )
    assert scope.narrow_document_ids(None) == frozenset({"doc_1", "doc_2"})
    # Client-requested IDs can only intersect, never expand.
    assert scope.narrow_document_ids(["doc_2", "doc_secret"]) == frozenset({"doc_2"})
    assert scope.narrow_document_ids(["doc_secret"]) == frozenset()

    assert scope.is_chunk_authorized("ws_1", "doc_1", 2, frozenset({"doc_1"})) is True
    assert scope.is_chunk_authorized("ws_other", "doc_1", 2, frozenset({"doc_1"})) is False
    assert scope.is_chunk_authorized("ws_1", "doc_1", 1, frozenset({"doc_1"})) is False
    assert scope.is_chunk_authorized("ws_1", "doc_3", 1, frozenset({"doc_1"})) is False

    empty_scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset(),
    )
    assert empty_scope.narrow_document_ids(None) == frozenset()
    assert empty_scope.narrow_document_ids(["doc_1"]) == frozenset()


def test_retriever_fails_closed_without_authorization_scope() -> None:
    store = _StubStore()
    embedder = _StubEmbedder()
    retriever = FaissDenseRetriever(vector_store=store, embedder=embedder)  # type: ignore[arg-type]

    with pytest.raises(InvalidEvidenceReferenceError, match="authorization scope"):
        retriever.retrieve("q_1", "What is verified?", top_k=3)

    with pytest.raises(InvalidEvidenceReferenceError, match="authorization scope"):
        retriever.retrieve_authorized(
            "q_1", "What is verified?", top_k=3, authorization_scope=None
        )

    assert embedder.calls == []
    assert store.search_calls == 0


def test_retriever_empty_scope_short_circuits_without_inference() -> None:
    store = _StubStore(hits=[(_make_chunk(document_id="doc_1"), 0.95)])
    embedder = _StubEmbedder()
    retriever = FaissDenseRetriever(vector_store=store, embedder=embedder)  # type: ignore[arg-type]

    empty_scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset(),
    )
    results = retriever.retrieve_authorized(
        query_id="q_empty",
        query_text="Find anything",
        top_k=5,
        authorization_scope=empty_scope,
    )
    assert results == []
    assert embedder.calls == []
    assert store.search_calls == 0


def test_retriever_validates_inputs_and_propagates_provider_failures() -> None:
    store = _StubStore()
    embedder = _StubEmbedder(should_fail=True)
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1"}),
    )
    retriever = FaissDenseRetriever(
        vector_store=store,  # type: ignore[arg-type]
        embedder=embedder,
        default_scope=scope,
    )

    with pytest.raises(ContractValidationError, match="query_id"):
        retriever.retrieve("   ", "valid query", top_k=3)
    with pytest.raises(ContractValidationError, match="query_text"):
        retriever.retrieve("q_1", "  ", top_k=3)
    with pytest.raises(ContractValidationError, match="top_k"):
        retriever.retrieve("q_1", "valid query", top_k=0)

    with pytest.raises(ProviderUnavailableError, match="Simulated embedder outage"):
        retriever.retrieve("q_1", "valid query", top_k=3)


def test_retriever_constructs_contract_compliant_retrieved_evidence() -> None:
    chunk = _make_chunk(document_id="doc_1", document_version=1)
    store = _StubStore(hits=[(chunk, 0.875)])
    embedder = _StubEmbedder()
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1"}),
    )
    retriever = FaissDenseRetriever(
        vector_store=store,  # type: ignore[arg-type]
        embedder=embedder,
        retrieval_config=RetrievalConfig(retrieval_config_id="dense_top5_v1"),
    )

    results = retriever.retrieve_authorized(
        query_id="q_42",
        query_text="What does evidence verification preserve?",
        top_k=5,
        authorization_scope=scope,
    )
    assert len(results) == 1
    item = results[0]
    assert item.query_id == "q_42"
    assert item.retrieval_config_id == "dense_top5_v1"
    assert item.retrieval_method == "dense"
    assert item.score == pytest.approx(0.875)
    assert item.score_semantics == "cosine_similarity_higher_is_better"
    assert item.rank == 1
    assert item.evidence.document_id == "doc_1"
    assert item.evidence.chunk_id == chunk.chunk_id
    assert item.evidence.original_text == chunk.text
