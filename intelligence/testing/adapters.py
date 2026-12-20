"""Deterministic synthetic test adapters and fixtures (NOT real AI inference)."""

from pathlib import Path
from typing import Literal

from intelligence.config.settings import ModelProviderConfig
from intelligence.pipeline.contracts import (
    AnswerResponse,
    CitationReference,
    EvidenceReference,
    GeneratedClaim,
    LatencyBreakdownMs,
    ModelMetadata,
    PageExtraction,
    QuestionRequest,
    TextChunk,
    VerificationResult,
)
from intelligence.pipeline.errors import InvalidEvidenceReferenceError, ProviderUnavailableError

SyntheticScenario = Literal[
    "successful_ingestion",
    "supported_claim",
    "insufficient_evidence",
    "contradicted_claim",
    "partial_answer",
    "full_abstention",
    "invalid_evidence_reference",
    "provider_failure",
]

SYNTHETIC_SCENARIOS: tuple[SyntheticScenario, ...] = (
    "successful_ingestion",
    "supported_claim",
    "insufficient_evidence",
    "contradicted_claim",
    "partial_answer",
    "full_abstention",
    "invalid_evidence_reference",
    "provider_failure",
)

_SYNTHETIC_EVIDENCE = EvidenceReference(
    evidence_id="ev_synth_001",
    document_id="doc_synth_001",
    document_version=1,
    chunk_id="chk_doc_synth_001_v1_p1_0",
    page_number=1,
    original_text="[SYNTHETIC FIXTURE] Embeddings initially execute on CPU.",
)

_SYNTHETIC_MODEL_META = ModelMetadata(
    generator_model_id="synthetic-test-generator",
    verifier_model_id="synthetic-test-verifier",
    embedding_model_id="synthetic-test-embedder",
    prompt_version="synthetic_v1",
)

_SYNTHETIC_LATENCY = LatencyBreakdownMs(
    retrieval_ms=1.0,
    generation_ms=2.0,
    verification_ms=1.0,
    total_ms=4.0,
)


def build_synthetic_ingestion_bundle(
    document_id: str = "doc_synth_001",
    document_version: int = 1,
) -> tuple[list[PageExtraction], list[TextChunk], list[list[float]]]:
    """Return synthetic ingestion outputs for platform integration testing."""
    text = "[SYNTHETIC FIXTURE] Embeddings initially execute on CPU."
    pages = [
        PageExtraction(
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            raw_text=text,
            normalized_text=text,
            extractor_name="synthetic_test_extractor",
            extractor_version="0.0.0-test",
            is_empty_text=False,
            suspected_scanned=False,
            char_count=len(text),
        )
    ]
    chunks = [
        TextChunk(
            chunk_id=f"chk_{document_id}_v{document_version}_p1_0",
            document_id=document_id,
            document_version=document_version,
            page_number=1,
            chunk_index=0,
            text=text,
            token_count=8,
            tokenizer_id="synthetic-tokenizer",
            chunking_config_id="synthetic_180_25",
            char_start=0,
            char_end=len(text),
        )
    ]
    embeddings = [[1.0, 0.0, 0.0]]
    return pages, chunks, embeddings


def build_synthetic_answer_response(
    scenario: SyntheticScenario,
    request: QuestionRequest | None = None,
) -> AnswerResponse:
    """Build deterministic synthetic AnswerResponse objects for Member 2 tests."""
    query_id = request.query_id if request else "qry_synth_001"
    workspace_id = request.workspace_id if request else "ws_synth_local"
    privacy_mode = request.privacy_mode if request else "local_private"

    if scenario == "provider_failure":
        raise ProviderUnavailableError("synthetic_test_provider", "Simulated provider failure")

    if scenario == "invalid_evidence_reference":
        raise InvalidEvidenceReferenceError(
            "Simulated invalid evidence reference: ev_missing_999 is not in authorized evidence"
        )

    if scenario == "supported_claim":
        claim = GeneratedClaim(
            claim_id="clm_synth_1",
            claim_text="[SYNTHETIC] Embeddings initially execute on CPU.",
            cited_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
        )
        ver = VerificationResult(
            claim_id=claim.claim_id,
            state="supported",
            evidence_ids_valid=True,
            checked_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
            verifier_model_id=_SYNTHETIC_MODEL_META.verifier_model_id,
            verification_latency_ms=1.0,
            verifier_failed=False,
        )
        cit = CitationReference(
            citation_index=1,
            claim_id=claim.claim_id,
            evidence=_SYNTHETIC_EVIDENCE,
        )
        return AnswerResponse(
            query_id=query_id,
            workspace_id=workspace_id,
            privacy_mode=privacy_mode,
            answer_outcome="answered",
            abstained=False,
            answer_text="[SYNTHETIC] Embeddings initially execute on CPU [1].",
            raw_claims_count=1,
            retained_claims=[claim],
            verifications=[ver],
            citations=[cit],
            model_metadata=_SYNTHETIC_MODEL_META,
            latency_ms=_SYNTHETIC_LATENCY,
        )

    if scenario == "partial_answer":
        supported_claim = GeneratedClaim(
            claim_id="clm_synth_1",
            claim_text="[SYNTHETIC] Embeddings initially execute on CPU.",
            cited_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
        )
        ver_1 = VerificationResult(
            claim_id="clm_synth_1",
            state="supported",
            evidence_ids_valid=True,
            checked_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
            verifier_model_id=_SYNTHETIC_MODEL_META.verifier_model_id,
            verification_latency_ms=1.0,
            verifier_failed=False,
        )
        ver_2 = VerificationResult(
            claim_id="clm_synth_2",
            state="insufficient",
            evidence_ids_valid=True,
            checked_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
            verifier_model_id=_SYNTHETIC_MODEL_META.verifier_model_id,
            verification_latency_ms=1.0,
            verifier_failed=False,
            rationale="[SYNTHETIC] Second claim lacked sufficient evidence and was filtered.",
        )
        cit = CitationReference(
            citation_index=1,
            claim_id=supported_claim.claim_id,
            evidence=_SYNTHETIC_EVIDENCE,
        )
        return AnswerResponse(
            query_id=query_id,
            workspace_id=workspace_id,
            privacy_mode=privacy_mode,
            answer_outcome="partially_answered",
            abstained=False,
            answer_text="[SYNTHETIC] Embeddings initially execute on CPU [1].",
            raw_claims_count=2,
            retained_claims=[supported_claim],
            verifications=[ver_1, ver_2],
            citations=[cit],
            model_metadata=_SYNTHETIC_MODEL_META,
            latency_ms=_SYNTHETIC_LATENCY,
        )

    if scenario == "contradicted_claim":
        ver = VerificationResult(
            claim_id="clm_synth_1",
            state="contradicted",
            evidence_ids_valid=True,
            checked_evidence_ids=[_SYNTHETIC_EVIDENCE.evidence_id],
            verifier_model_id=_SYNTHETIC_MODEL_META.verifier_model_id,
            verification_latency_ms=1.0,
            verifier_failed=False,
            rationale="[SYNTHETIC] Claim contradicted retrieved evidence.",
        )
        return AnswerResponse(
            query_id=query_id,
            workspace_id=workspace_id,
            privacy_mode=privacy_mode,
            answer_outcome="abstained",
            abstained=True,
            abstention_reason="contradictory_evidence",
            abstention_detail="[SYNTHETIC] Generated claim contradicted retrieved evidence.",
            answer_text="Unable to provide a verified answer from the retrieved evidence.",
            raw_claims_count=1,
            retained_claims=[],
            verifications=[ver],
            citations=[],
            model_metadata=_SYNTHETIC_MODEL_META,
            latency_ms=_SYNTHETIC_LATENCY,
        )

    if scenario == "insufficient_evidence":
        return AnswerResponse(
            query_id=query_id,
            workspace_id=workspace_id,
            privacy_mode=privacy_mode,
            answer_outcome="abstained",
            abstained=True,
            abstention_reason="insufficient_evidence",
            abstention_detail=(
                "[SYNTHETIC] Retrieved evidence is insufficient to verify the answer; "
                "this does not prove the information is absent from the entire corpus."
            ),
            answer_text="Insufficient verified evidence to answer this question.",
            raw_claims_count=1,
            retained_claims=[],
            verifications=[],
            citations=[],
            model_metadata=_SYNTHETIC_MODEL_META,
            latency_ms=_SYNTHETIC_LATENCY,
        )

    # full_abstention (or fallback)
    return AnswerResponse(
        query_id=query_id,
        workspace_id=workspace_id,
        privacy_mode=privacy_mode,
        answer_outcome="abstained",
        abstained=True,
        abstention_reason="no_relevant_evidence",
        abstention_detail="[SYNTHETIC] No relevant evidence was retrieved.",
        answer_text="No relevant evidence found to answer this question.",
        raw_claims_count=0,
        retained_claims=[],
        verifications=[],
        citations=[],
        model_metadata=_SYNTHETIC_MODEL_META,
        latency_ms=_SYNTHETIC_LATENCY,
    )


class DeterministicTestPDFExtractor:
    """Synthetic PDFExtractor adapter for independent platform testing."""

    def extract_pages(
        self,
        pdf_path: Path,
        document_id: str,
        document_version: int,
    ) -> list[PageExtraction]:
        pages, _, _ = build_synthetic_ingestion_bundle(document_id, document_version)
        return pages


class DeterministicTestLLMProvider:
    """Synthetic LLMProvider adapter that returns fixed text or simulates failure."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelProviderConfig,
        model_id: str | None = None,
    ) -> str:
        if self.fail:
            raise ProviderUnavailableError("synthetic_test_llm", "Simulated provider failure")
        return '{"claims": [{"claim_id": "clm_synth_1", "cited_evidence_ids": ["ev_synth_001"]}]}'


class DeterministicTestQAPipeline:
    """Synthetic QAPipeline returning predetermined AnswerResponse scenarios."""

    def __init__(self, scenario: SyntheticScenario = "supported_claim") -> None:
        self.scenario: SyntheticScenario = scenario

    def answer_question(self, request: QuestionRequest) -> AnswerResponse:
        return build_synthetic_answer_response(self.scenario, request=request)
