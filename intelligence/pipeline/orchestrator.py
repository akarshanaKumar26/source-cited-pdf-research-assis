"""Public orchestration boundary for document ingestion and QA execution."""

import time
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from intelligence.abstention.interfaces import SelectiveAnswerer, UnimplementedSelectiveAnswerer
from intelligence.abstention.selective_answerer import assemble_verified_answer_text
from intelligence.chunking.interfaces import PageAwareChunker, UnimplementedPageAwareChunker
from intelligence.citations.interfaces import CitationResolver, UnimplementedCitationResolver
from intelligence.citations.resolver import DeterministicCitationResolver
from intelligence.config.settings import IntelligenceConfig
from intelligence.embeddings.interfaces import EmbeddingProvider, UnimplementedEmbeddingProvider
from intelligence.generation.interfaces import AnswerGenerator, UnimplementedAnswerGenerator
from intelligence.generation.prompts import PROMPT_VERSION
from intelligence.generation.structured_generator import OllamaAnswerGenerator
from intelligence.ingestion.interfaces import PDFExtractor, UnimplementedPDFExtractor
from intelligence.pipeline.contracts import (
    AnswerResponse,
    CitationReference,
    GeneratedClaim,
    LatencyBreakdownMs,
    ModelMetadata,
    PageExtraction,
    QuestionRequest,
    RetrievalMethod,
    RetrievedEvidence,
    TextChunk,
    VerificationResult,
)
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    ProviderUnavailableError,
)
from intelligence.preprocessing.interfaces import TextNormalizer, UnimplementedTextNormalizer
from intelligence.providers.interfaces import LLMProvider, UnimplementedLLMProvider
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.retrieval.dense.faiss_retriever import FaissDenseRetriever
from intelligence.retrieval.dense.interfaces import DenseRetriever, UnimplementedDenseRetriever
from intelligence.retrieval.fusion.interfaces import (
    HybridFusionRetriever,
    UnimplementedHybridFusionRetriever,
)
from intelligence.retrieval.fusion.rrf_retriever import RRFHybridRetriever
from intelligence.retrieval.sparse.bm25_retriever import BM25SparseRetriever
from intelligence.retrieval.sparse.interfaces import SparseRetriever, UnimplementedSparseRetriever
from intelligence.verification.claim_extractor import AtomicClaimExtractor
from intelligence.verification.interfaces import ClaimVerifier, UnimplementedClaimVerifier
from intelligence.verification.nli_verifier import NLIEvidenceVerifier


class DraftAnswerResult(BaseModel):
    """Explicitly unverified experimental draft-generation output (pre-verification)."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    retrieval_mode: RetrievalMethod
    retrieved_evidence: list[RetrievedEvidence]
    answer_text: str
    insufficient_evidence: bool
    generated_claims: list[GeneratedClaim]
    citations: list[CitationReference]
    model_id: str
    prompt_version: str = PROMPT_VERSION
    latency_ms: float = Field(ge=0.0)
    verified: Literal[False] = False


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
        sparse_retriever: SparseRetriever | None = None,
        hybrid_retriever: HybridFusionRetriever | None = None,
        provider: LLMProvider | None = None,
        generator: AnswerGenerator | None = None,
        verifier: ClaimVerifier | None = None,
        citation_resolver: CitationResolver | None = None,
        selective_answerer: SelectiveAnswerer | None = None,
        claim_extractor: AtomicClaimExtractor | None = None,
        default_authorization_scope: RetrievalAuthorizationScope | None = None,
    ) -> None:
        self.config = config or IntelligenceConfig()
        self.extractor = extractor or UnimplementedPDFExtractor()
        self.normalizer = normalizer or UnimplementedTextNormalizer()
        self.chunker = chunker or UnimplementedPageAwareChunker()
        self.embedder = embedder or UnimplementedEmbeddingProvider()
        self.retriever = retriever or UnimplementedDenseRetriever()
        self.sparse_retriever = sparse_retriever or UnimplementedSparseRetriever()
        self.hybrid_retriever = hybrid_retriever or UnimplementedHybridFusionRetriever()
        self.provider = provider or UnimplementedLLMProvider()
        self.generator = generator or UnimplementedAnswerGenerator()
        self.verifier = verifier or UnimplementedClaimVerifier()
        self.citation_resolver = citation_resolver or UnimplementedCitationResolver()
        self.selective_answerer = selective_answerer or UnimplementedSelectiveAnswerer()
        self.claim_extractor = claim_extractor or AtomicClaimExtractor()
        self._default_authorization_scope = default_authorization_scope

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
        """QAPipeline protocol entry point; fails closed unless authorization scope is bound."""
        if isinstance(self.retriever, UnimplementedDenseRetriever):
            return self.retriever.retrieve(
                request.query_id, request.question_text, self.config.retrieval.top_k
            )  # type: ignore[return-value]
        return self.answer_question_authorized(
            request,
            authorization_scope=self._default_authorization_scope,
        )

    def answer_question_authorized(
        self,
        request: QuestionRequest,
        *,
        authorization_scope: RetrievalAuthorizationScope | None,
        retrieval_mode: RetrievalMethod | None = None,
    ) -> AnswerResponse:
        """Execute full verified RAG pipeline and return canonical AnswerResponse."""
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope (fail-closed)."
            )

        t_total_start = time.perf_counter()
        eff_top_k = (
            request.processing_options.top_k
            if request.processing_options and request.processing_options.top_k
            else self.config.retrieval.top_k
        )
        eff_mode: RetrievalMethod = (
            retrieval_mode
            or (
                request.processing_options.retrieval_method
                if request.processing_options and request.processing_options.retrieval_method
                else self.config.retrieval.method
            )
        )

        # 1. Authorized retrieval (or short-circuit on empty authorized scope)
        t_ret_start = time.perf_counter()
        if not authorization_scope.narrow_document_ids(request.document_ids):
            hits: list[RetrievedEvidence] = []
        else:
            hits = self._retrieve_authorized_hits(
                query_id=request.query_id,
                question_text=request.question_text,
                top_k=eff_top_k,
                authorization_scope=authorization_scope,
                requested_document_ids=request.document_ids,
                retrieval_mode=eff_mode,
            )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        model_meta = ModelMetadata(
            generator_model_id=self.config.model_provider.generator_model_id,
            verifier_model_id=self.config.model_provider.verifier_model_id,
            embedding_model_id=self.config.embeddings.model_id,
            prompt_version=self.config.model_provider.prompt_version,
        )

        if not hits:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return AnswerResponse(
                query_id=request.query_id,
                workspace_id=authorization_scope.workspace_id,
                privacy_mode=request.privacy_mode,
                answer_outcome="abstained",
                abstained=True,
                abstention_reason="no_relevant_evidence",
                abstention_detail="No authorized evidence was retrieved for this query.",
                answer_text=assemble_verified_answer_text(
                    outcome="abstained",
                    abstention_reason="no_relevant_evidence",
                    retained_claims=[],
                    citations=[],
                ),
                raw_claims_count=0,
                retained_claims=[],
                verifications=[],
                citations=[],
                model_metadata=model_meta,
                latency_ms=LatencyBreakdownMs(
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    verification_ms=0.0,
                    total_ms=total_ms,
                ),
            )

        # 2. Draft generation + atomic claim extraction
        t_gen_start = time.perf_counter()
        if isinstance(self.generator, OllamaAnswerGenerator):
            draft, _ = self.generator.generate_draft(
                question_text=request.question_text,
                evidence=hits,
                config=self.config.model_provider,
                authorization_scope=authorization_scope,
            )
            claims = self.claim_extractor.extract_claims(draft)
        else:
            raw_text, claims = self.generator.generate_claims(
                request.question_text, hits, self.config.model_provider
            )
            _ = raw_text
        generation_ms = (time.perf_counter() - t_gen_start) * 1000.0

        # 3. Claim-level semantic verification
        evidence_by_id = {h.evidence.evidence_id: h.evidence for h in hits}
        t_ver_start = time.perf_counter()
        verifications: list[VerificationResult]
        if isinstance(self.verifier, NLIEvidenceVerifier):
            verifications = self.verifier.verify_claims_with_scope(
                claims=claims,
                evidence_by_id=evidence_by_id,
                config=self.config.model_provider,
                authorization_scope=authorization_scope,
                all_authorized_evidence=[h.evidence for h in hits],
                question_text=request.question_text,
                require_scope=True,
            )
        else:
            verifications = self.verifier.verify_claims(
                claims, evidence_by_id, self.config.model_provider
            )
        verification_ms = (time.perf_counter() - t_ver_start) * 1000.0

        failed_ver = next((v for v in verifications if v.verifier_failed), None)
        if failed_ver is not None:
            raise ProviderUnavailableError(
                "nli_verifier",
                failed_ver.failure_reason or "Evidence verification failed.",
            )

        # 4. Selective answering + deterministic citation resolution + safe answer assembly
        outcome, abstained, reason, retained = self.selective_answerer.select_answer(
            claims, verifications
        )
        if isinstance(self.citation_resolver, DeterministicCitationResolver):
            citations = self.citation_resolver.resolve_citations(
                retained, evidence_by_id, authorization_scope=authorization_scope
            )
        else:
            citations = self.citation_resolver.resolve_citations(retained, evidence_by_id)

        final_answer_text = assemble_verified_answer_text(
            outcome=outcome,
            abstention_reason=reason,
            retained_claims=retained,
            citations=citations,
        )
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return AnswerResponse(
            query_id=request.query_id,
            workspace_id=authorization_scope.workspace_id,
            privacy_mode=request.privacy_mode,
            answer_outcome=outcome,
            abstained=abstained,
            abstention_reason=reason,
            answer_text=final_answer_text,
            raw_claims_count=len(claims),
            retained_claims=retained,
            verifications=verifications,
            citations=citations,
            model_metadata=model_meta,
            latency_ms=LatencyBreakdownMs(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                verification_ms=verification_ms,
                total_ms=total_ms,
            ),
        )

    def _retrieve_authorized_hits(
        self,
        *,
        query_id: str,
        question_text: str,
        top_k: int,
        authorization_scope: RetrievalAuthorizationScope,
        requested_document_ids: list[str] | None,
        retrieval_mode: RetrievalMethod,
    ) -> list[RetrievedEvidence]:
        if retrieval_mode == "dense":
            if isinstance(self.retriever, FaissDenseRetriever):
                return self.retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            return self.retriever.retrieve(
                query_id=query_id,
                query_text=question_text,
                top_k=top_k,
                document_ids=list(
                    authorization_scope.narrow_document_ids(requested_document_ids)
                ),
            )
        if retrieval_mode == "sparse":
            if isinstance(self.sparse_retriever, BM25SparseRetriever):
                return self.sparse_retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            return self.sparse_retriever.retrieve(
                query_id=query_id,
                query_text=question_text,
                top_k=top_k,
                document_ids=list(
                    authorization_scope.narrow_document_ids(requested_document_ids)
                ),
            )
        if retrieval_mode == "hybrid_rrf":
            if isinstance(self.hybrid_retriever, RRFHybridRetriever):
                return self.hybrid_retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            raise ContractValidationError("hybrid_rrf mode requires RRFHybridRetriever")
        raise ContractValidationError(f"Unsupported retrieval_mode: {retrieval_mode}")

    def generate_draft_answer(
        self,
        *,
        query_id: str,
        question_text: str,
        authorization_scope: RetrievalAuthorizationScope | None,
        requested_document_ids: list[str] | None = None,
        retrieval_mode: RetrievalMethod | None = None,
        top_k: int | None = None,
    ) -> DraftAnswerResult:
        """Experimental unverified source-cited draft RAG path (no verification/abstention)."""
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope (fail-closed)."
            )
        if not query_id or not query_id.strip():
            raise ContractValidationError("query_id must be non-empty")
        if not isinstance(question_text, str) or not question_text.strip():
            raise ContractValidationError("question_text must be non-empty")

        t0 = time.perf_counter()
        eff_mode: RetrievalMethod = retrieval_mode or self.config.retrieval.method
        eff_top_k = top_k if top_k is not None else self.config.retrieval.top_k

        if not authorization_scope.narrow_document_ids(requested_document_ids):
            return DraftAnswerResult(
                query_id=query_id,
                retrieval_mode=eff_mode,
                retrieved_evidence=[],
                answer_text="No authorized documents available for this query.",
                insufficient_evidence=True,
                generated_claims=[],
                citations=[],
                model_id=self.config.model_provider.generator_model_id,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if eff_mode == "dense":
            if isinstance(self.retriever, FaissDenseRetriever):
                hits = self.retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=eff_top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            else:
                hits = self.retriever.retrieve(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=eff_top_k,
                    document_ids=list(
                        authorization_scope.narrow_document_ids(requested_document_ids)
                    ),
                )
        elif eff_mode == "sparse":
            if isinstance(self.sparse_retriever, BM25SparseRetriever):
                hits = self.sparse_retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=eff_top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            else:
                hits = self.sparse_retriever.retrieve(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=eff_top_k,
                    document_ids=list(
                        authorization_scope.narrow_document_ids(requested_document_ids)
                    ),
                )
        elif eff_mode == "hybrid_rrf":
            if isinstance(self.hybrid_retriever, RRFHybridRetriever):
                hits = self.hybrid_retriever.retrieve_authorized(
                    query_id=query_id,
                    query_text=question_text,
                    top_k=eff_top_k,
                    authorization_scope=authorization_scope,
                    requested_document_ids=requested_document_ids,
                )
            else:
                raise ContractValidationError(
                    "hybrid_rrf mode requires RRFHybridRetriever"
                )
        else:
            raise ContractValidationError(f"Unsupported retrieval_mode: {eff_mode}")

        if isinstance(self.generator, OllamaAnswerGenerator):
            draft, claims = self.generator.generate_draft(
                question_text=question_text,
                evidence=hits,
                config=self.config.model_provider,
                authorization_scope=authorization_scope,
            )
            answer_text = draft.answer_text
            insufficient = draft.insufficient_evidence
        else:
            answer_text, claims = self.generator.generate_claims(
                question_text=question_text,
                evidence=hits,
                config=self.config.model_provider,
            )
            insufficient = len(claims) == 0

        evidence_by_id = {h.evidence.evidence_id: h.evidence for h in hits}
        if isinstance(self.citation_resolver, DeterministicCitationResolver):
            citations = self.citation_resolver.resolve_citations(
                claims,
                evidence_by_id,
                authorization_scope=authorization_scope,
            )
        else:
            citations = self.citation_resolver.resolve_citations(claims, evidence_by_id)

        return DraftAnswerResult(
            query_id=query_id,
            retrieval_mode=eff_mode,
            retrieved_evidence=hits,
            answer_text=answer_text,
            insufficient_evidence=insufficient,
            generated_claims=claims,
            citations=citations,
            model_id=self.config.model_provider.generator_model_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
