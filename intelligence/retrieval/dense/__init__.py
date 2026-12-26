"""Dense retrieval interfaces and FAISS implementation."""

from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
from intelligence.retrieval.dense.faiss_store import FaissVectorStore, IndexedChunkRecord
from intelligence.retrieval.dense.interfaces import DenseRetriever, UnimplementedDenseRetriever

__all__ = [
    "DenseRetriever",
    "FaissDenseRetriever",
    "FaissVectorStore",
    "IndexedChunkRecord",
    "RetrievalAuthorizationScope",
    "UnimplementedDenseRetriever",
]
