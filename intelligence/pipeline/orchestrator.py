"""Public orchestration boundary for document ingestion and QA execution."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from intelligence.abstention.interfaces import SelectiveAnswerer, UnimplementedSelectiveAnswerer
from intelligence.chunking.interfaces import PageAwareChunker, UnimplementedPageAwareChunker
from intelligence.citations.interfaces import CitationResolver, UnimplementedCitationResolver
from intelligence.config.settings import IntelligenceConfig
from intelligence.embeddings.interfaces import EmbeddingProvider, UnimplementedEmbeddingProvider
from intelligence.generation.interfaces import AnswerGenerator, UnimplementedAnswerGenerator
from intelligence.ingestion.interfaces import PDFExtractor, UnimplementedPDFExtractor
from intelligence.pipeline.contracts import (
    AnswerResponse,
    PageExtraction,
    QuestionRequest,
    TextChunk,
)
from intelligence.pipeline.errors import ContractValidationError
from intelligence.preprocessing.interfaces import TextNormalizer, UnimplementedTextNormalizer
from intelligence.providers.interfaces import LLMProvider, UnimplementedLLMProvider
from intelligence.retrieval.dense.interfaces import DenseRetriever, UnimplementedDenseRetriever
from intelligence.verification.interfaces import ClaimVerifier, UnimplementedClaimVerifier


@runtime_checkable
class ExtractionChunkingPipeline(Protocol):
    """Public contract for Phase 2 extraction, normalization, and chunking."""

    def extract_and_chunk_document(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> tuple[list[PageExtraction], list[TextChunk]]:
        """Extract, normalize, and chunk a PDF without requiring embeddings."""
        ...


@runtime_checkable
class IngestionPipeline(Protocol):
    """Public contract for synchronous document ingestion orchestration."""

    def ingest_document(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> tuple[list[PageExtraction], list[TextChunk], list[list[float]]]:
        """Extract, normalize, chunk, and embed a PDF document."""
        ...


@runtime_checkable
class QAPipeline(Protocol):
    """Public contract for verified question-answering orchestration."""

    def answer_question(
        self,
        request: QuestionRequest,
    ) -> AnswerResponse:
        """Retrieve evidence, generate claims, verify, abstain if needed, and cite."""
        ...


class IntelligenceOrchestrator:
    """Composable orchestrator wiring intelligence interfaces (Phase 1 foundation)."""

    def __init__(
        self,
        config: IntelligenceConfig | None = None,
        extractor: PDFExtractor | None = None,
        normalizer: TextNormalizer | None = None,
        chunker: PageAwareChunker | None = None,
        embedder: EmbeddingProvider | None = None,
        retriever: DenseRetriever | None = None,
        provider: LLMProvider | None = None,
        generator: AnswerGenerator | None = None,
        verifier: ClaimVerifier | None = None,
        citation_resolver: CitationResolver | None = None,
        selective_answerer: SelectiveAnswerer | None = None,
    ) -> None:
        self.config = config or IntelligenceConfig()
        self.extractor = extractor or UnimplementedPDFExtractor()
        self.normalizer = normalizer or UnimplementedTextNormalizer()
        self.chunker = chunker or UnimplementedPageAwareChunker()
        self.embedder = embedder or UnimplementedEmbeddingProvider()
        self.retriever = retriever or UnimplementedDenseRetriever()
        self.provider = provider or UnimplementedLLMProvider()
        self.generator = generator or UnimplementedAnswerGenerator()
        self.verifier = verifier or UnimplementedClaimVerifier()
        self.citation_resolver = citation_resolver or UnimplementedCitationResolver()
        self.selective_answerer = selective_answerer or UnimplementedSelectiveAnswerer()

    def extract_and_chunk_document(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> tuple[list[PageExtraction], list[TextChunk]]:
        """Run Phase 2 extraction, normalization, and page-aware chunking without embeddings."""
        pages = self.extractor.extract_pages(pdf_path, document_id, document_version)
        normalized = [self.normalizer.normalize_page(p) for p in pages]
        chunks = self.chunker.chunk_pages(normalized, self.config.chunking)
        return normalized, chunks

    def ingest_document(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> tuple[list[PageExtraction], list[TextChunk], list[list[float]]]:
        normalized, chunks = self.extract_and_chunk_document(
            pdf_path, document_id, document_version
        )
        if not chunks:
            return normalized, [], []
        embeddings = self.embedder.embed_texts(
            [c.text for c in chunks], self.config.embeddings
        )
        if len(embeddings) != len(chunks):
            raise ContractValidationError(
                f"Embedding count mismatch: {len(embeddings)} embeddings for {len(chunks)} chunks"
            )
        return normalized, chunks, embeddings

    def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        top_k = (
            request.processing_options.top_k
            if request.processing_options and request.processing_options.top_k
            else self.config.retrieval.top_k
        )
        hits = self.retriever.retrieve(
            query_id=request.query_id,
            query_text=request.question_text,
            top_k=top_k,
            document_ids=request.document_ids,
        )
        raw_text, claims = self.generator.generate_claims(
            request.question_text, hits, self.config.model_provider
        )
        evidence_by_id = {h.evidence.evidence_id: h.evidence for h in hits}
        verifications = self.verifier.verify_claims(
            claims, evidence_by_id, self.config.model_provider
        )
        outcome, abstained, reason, retained = self.selective_answerer.select_answer(
            claims, verifications
        )
        citations = self.citation_resolver.resolve_citations(retained, evidence_by_id)
        raise NotImplementedError(
            "Full AnswerResponse assembly is deferred until Phases 4-5; "
            f"received outcome={outcome}, abstained={abstained}, reason={reason}, "
            f"raw_len={len(raw_text)}, citations={len(citations)}."
        )
