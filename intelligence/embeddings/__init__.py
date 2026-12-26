"""Embedding interfaces and Sentence Transformers provider."""

from intelligence.embeddings.interfaces import EmbeddingProvider, UnimplementedEmbeddingProvider
from intelligence.embeddings.provisioning import (
    DEFAULT_EMBEDDING_MODEL_ID,
    EXPECTED_EMBEDDING_DIMENSION,
    EXPECTED_MAX_SEQ_LENGTH,
    PINNED_MODEL_REVISION,
    REQUIRED_MODEL_FILES,
)
from intelligence.embeddings.sentence_transformers_provider import (
    SentenceTransformersProvider,
    validate_embedding_vectors,
)

__all__ = [
    "DEFAULT_EMBEDDING_MODEL_ID",
    "EXPECTED_EMBEDDING_DIMENSION",
    "EXPECTED_MAX_SEQ_LENGTH",
    "PINNED_MODEL_REVISION",
    "REQUIRED_MODEL_FILES",
    "EmbeddingProvider",
    "SentenceTransformersProvider",
    "UnimplementedEmbeddingProvider",
    "validate_embedding_vectors",
]
