"""Authorization-aware FAISS dense retriever integrating SentenceTransformersProvider."""

from intelligence.citations.evidence_ids import build_evidence_reference
from intelligence.config.settings import EmbeddingConfig, RetrievalConfig
from intelligence.embeddings.interfaces import EmbeddingProvider
from intelligence.pipeline.contracts import RetrievedEvidence
from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_store import FaissVectorStore


class FaissDenseRetriever:
    """Exact cosine-similarity dense retriever over FAISS IndexFlatIP."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        embedder: EmbeddingProvider,
        embedding_config: EmbeddingConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
        default_scope: RetrievalAuthorizationScope | None = None,
    ) -> None:
        self._store = vector_store
        self._embedder = embedder
        self._embedding_config = embedding_config or EmbeddingConfig()
        self._retrieval_config = retrieval_config or RetrievalConfig()
        self._default_scope = default_scope

    def retrieve(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """DenseRetriever protocol method; fails closed when no authorization scope is bound."""
        if self._default_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope; call retrieve_authorized() with "
                "application-resolved RetrievalAuthorizationScope."
            )
        return self.retrieve_authorized(
            query_id=query_id,
            query_text=query_text,
            top_k=top_k,
            authorization_scope=self._default_scope,
            requested_document_ids=document_ids,
        )

    def retrieve_authorized(
        self,
        query_id: str,
        query_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope | None,
        requested_document_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """Embed query and return top-k authorized RetrievedEvidence items."""
        if not query_id or not query_id.strip():
            raise ContractValidationError("query_id must be a non-empty string")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ContractValidationError("query_text must be a non-empty string")
        if top_k < 1:
            raise ContractValidationError("top_k must be >= 1")
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope (fail-closed)."
            )

        # Short-circuit empty authorized scope before invoking embedding inference.
        if not authorization_scope.narrow_document_ids(requested_document_ids):
            return []

        query_vectors = self._embedder.embed_texts([query_text], self._embedding_config)
        if len(query_vectors) != 1:
            raise ContractValidationError("Expected exactly 1 query embedding vector")

        hits = self._store.search_authorized(
            query_vector=query_vectors[0],
            top_k=top_k,
            authorization_scope=authorization_scope,
            requested_document_ids=requested_document_ids,
        )
        return [
            RetrievedEvidence(
                query_id=query_id,
                retrieval_config_id=self._retrieval_config.retrieval_config_id,
                evidence=build_evidence_reference(query_id, chunk),
                retrieval_method="dense",
                score=score,
                score_semantics="cosine_similarity_higher_is_better",
                rank=rank_idx,
            )
            for rank_idx, (chunk, score) in enumerate(hits, start=1)
        ]
