"""Typed contract adapters and reusable runtime validators for contract v1.0.0."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError

CONTRACT_VERSION: Literal["1.0.0"] = "1.0.0"

WorkspacePrivacyMode = Literal["local_private", "cloud_synced"]
DocumentProcessingState = Literal["pending", "processing", "ready", "failed"]
ProcessingStage = Literal[
    "queued",
    "extracting",
    "normalizing",
    "chunking",
    "embedding",
    "indexing",
    "completed",
    "failed",
]
VerificationState = Literal["supported", "contradicted", "insufficient"]
AnswerOutcome = Literal["answered", "partially_answered", "abstained"]
AbstentionReason = Literal[
    "no_relevant_evidence",
    "insufficient_evidence",
    "all_claims_unsupported",
    "contradictory_evidence",
    "invalid_citations_detected",
    "verifier_unavailable",
]
RetrievalMethod = Literal["dense", "sparse", "hybrid_rrf"]
ScoreSemantics = Literal[
    "cosine_similarity_higher_is_better",
    "l2_distance_lower_is_better",
    "bm25_unbounded_higher_is_better",
    "rrf_rank_fusion_higher_is_better",
]


class StrictContractModel(BaseModel):
    """Base model enforcing strict contract v1.0.0 schema conformance."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    def to_contract_dict(self) -> dict:
        """Serialize to JSON-compatible dict omitting None optional fields."""
        return self.model_dump(mode="json", exclude_none=True)


class EvidenceReference(StrictContractModel):
    """Trusted server-resolved evidence reference; original_text is never model-generated."""

    evidence_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    original_text: str = Field(min_length=1)


class DocumentMetadata(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    workspace_id: str = Field(min_length=1)
    owner_id: str | None = Field(default=None, min_length=1)
    privacy_mode: WorkspacePrivacyMode
    filename: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    file_size_bytes: int | None = Field(default=None, ge=0)
    page_count: int = Field(ge=0)
    processing_state: DocumentProcessingState
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class PageExtraction(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    page_number: int = Field(ge=1)
    raw_text: str
    normalized_text: str
    extractor_name: str = Field(min_length=1)
    extractor_version: str = Field(min_length=1)
    is_empty_text: bool
    suspected_scanned: bool
    char_count: int | None = Field(default=None, ge=0)


class TextChunk(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=0)
    tokenizer_id: str = Field(min_length=1)
    chunking_config_id: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def check_offsets(self) -> "TextChunk":
        if self.char_end < self.char_start:
            raise ValueError("char_end must be greater than or equal to char_start")
        return self


class RetrievedEvidence(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    query_id: str = Field(min_length=1)
    retrieval_config_id: str = Field(min_length=1)
    evidence: EvidenceReference
    retrieval_method: RetrievalMethod
    score: float
    score_semantics: ScoreSemantics
    rank: int = Field(ge=1)


class GeneratedClaim(StrictContractModel):
    """Atomic generated claim; raw experimental claims may have empty/invalid citations."""

    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    cited_evidence_ids: list[str]


class VerificationResult(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    claim_id: str = Field(min_length=1)
    state: VerificationState
    evidence_ids_valid: bool
    checked_evidence_ids: list[str]
    verifier_model_id: str = Field(min_length=1)
    verification_latency_ms: float = Field(ge=0.0)
    verifier_failed: bool
    failure_reason: str | None = None
    rationale: str | None = None

    @model_validator(mode="after")
    def check_verifier_failure_safety(self) -> "VerificationResult":
        if self.verifier_failed and self.state != "insufficient":
            raise ValueError("When verifier_failed is true, state must be 'insufficient'")
        return self


class CitationReference(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    citation_index: int = Field(ge=1)
    claim_id: str = Field(min_length=1)
    evidence: EvidenceReference


class QuestionProcessingOptions(StrictContractModel):
    """Safe user-facing retrieval options (no verification/abstention bypass flags)."""

    top_k: int | None = Field(default=None, ge=1, le=50)
    retrieval_method: RetrievalMethod | None = None


class QuestionRequest(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    query_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    privacy_mode: WorkspacePrivacyMode
    question_text: str = Field(min_length=1)
    document_ids: list[str] | None = None
    processing_options: QuestionProcessingOptions | None = None


class ModelMetadata(StrictContractModel):
    generator_model_id: str = Field(min_length=1)
    verifier_model_id: str = Field(min_length=1)
    embedding_model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)


class LatencyBreakdownMs(StrictContractModel):
    retrieval_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    verification_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)


class AnswerResponse(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    query_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    privacy_mode: WorkspacePrivacyMode
    answer_outcome: AnswerOutcome
    abstained: bool
    abstention_reason: AbstentionReason | None = None
    abstention_detail: str | None = None
    answer_text: str
    raw_claims_count: int | None = Field(default=None, ge=0)
    retained_claims: list[GeneratedClaim]
    verifications: list[VerificationResult]
    citations: list[CitationReference]
    model_metadata: ModelMetadata
    latency_ms: LatencyBreakdownMs


class ErrorResponse(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    error_code: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    message: str = Field(min_length=1)
    request_id: str | None = Field(default=None, min_length=1)
    retryable: bool | None = None


class ProcessingJob(StrictContractModel):
    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    job_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    workspace_id: str = Field(min_length=1)
    status: DocumentProcessingState
    stage: ProcessingStage
    error: ErrorResponse | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class WorkspacePrivacyConfig(StrictContractModel):
    """Workspace privacy & sync consent contract (requires app-layer authz too)."""

    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    workspace_id: str = Field(min_length=1)
    privacy_mode: WorkspacePrivacyMode
    sync_consent_granted: bool
    sync_consent_timestamp: datetime | None = None

    @model_validator(mode="after")
    def check_cloud_sync_consent(self) -> "WorkspacePrivacyConfig":
        if (
            self.privacy_mode == "cloud_synced"
            and (not self.sync_consent_granted or self.sync_consent_timestamp is None)
        ):
            raise ValueError(
                "cloud_synced mode requires sync_consent_granted=True and sync_consent_timestamp"
            )
        if self.sync_consent_granted and self.sync_consent_timestamp is None:
            raise ValueError("sync_consent_timestamp is required when sync_consent_granted=True")
        return self


class ExperimentRetrievalConfig(StrictContractModel):
    method: RetrievalMethod
    top_k: int = Field(ge=1)
    chunk_size: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)
    rrf_k: int | None = Field(default=None, ge=1)


class ExperimentOptions(StrictContractModel):
    enable_verification: bool | None = None
    allow_abstention: bool | None = None


class ExperimentMetadata(StrictContractModel):
    """Research-only metadata preserving raw unverified claims for Groups A-D."""

    contract_version: Literal["1.0.0"] = CONTRACT_VERSION
    experiment_id: str = Field(min_length=1)
    experiment_group: Literal["A", "B", "C", "D"]
    dataset_version: str = Field(min_length=1)
    generator_model_id: str = Field(min_length=1)
    verifier_model_id: str | None = Field(default=None, min_length=1)
    embedding_model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    chunking_config_id: str | None = Field(default=None, min_length=1)
    retrieval_config: ExperimentRetrievalConfig
    timing_ms: LatencyBreakdownMs
    raw_claims: list[GeneratedClaim] | None = None
    experiment_options: ExperimentOptions | None = None


def validate_chunk_sequence(chunks: list[TextChunk]) -> None:
    """Ensure chunk_id uniqueness and document-version provenance consistency."""
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            raise ContractValidationError(f"Duplicate chunk_id detected: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)


def validate_evidence_set(
    evidence_items: list[RetrievedEvidence],
    authorized_document_ids: set[str] | None = None,
    expected_document_versions: dict[str, int] | None = None,
) -> dict[str, EvidenceReference]:
    """Ensure evidence_id uniqueness, scope authorization, and version provenance."""
    by_id: dict[str, EvidenceReference] = {}
    for item in evidence_items:
        ev = item.evidence
        if ev.evidence_id in by_id:
            raise InvalidEvidenceReferenceError(
                f"Duplicate evidence_id in retrieved set: {ev.evidence_id}"
            )
        if authorized_document_ids is not None and ev.document_id not in authorized_document_ids:
            raise InvalidEvidenceReferenceError(
                f"Evidence {ev.evidence_id} references unauthorized document_id: {ev.document_id}"
            )
        if expected_document_versions is not None:
            expected_ver = expected_document_versions.get(ev.document_id)
            if expected_ver is not None and ev.document_version != expected_ver:
                raise InvalidEvidenceReferenceError(
                    f"Evidence {ev.evidence_id} has document_version={ev.document_version}, "
                    f"expected {expected_ver} for {ev.document_id}"
                )
        by_id[ev.evidence_id] = ev
    return by_id


def validate_verified_answer(
    answer: AnswerResponse,
    authorized_evidence_ids: set[str],
    trusted_evidence_by_id: dict[str, EvidenceReference] | None = None,
    authorized_document_ids: set[str] | None = None,
    expected_document_versions: dict[str, int] | None = None,
) -> None:
    """Enforce runtime invariants for verified user-facing AnswerResponse payloads."""
    if answer.abstained != (answer.answer_outcome == "abstained"):
        raise ContractValidationError(
            "abstained boolean must match answer_outcome == 'abstained'"
        )
    if answer.abstained:
        if answer.abstention_reason is None:
            raise ContractValidationError(
                "abstention_reason is required when answer_outcome is 'abstained'"
            )
        if answer.retained_claims or answer.citations:
            raise ContractValidationError(
                "Abstained responses must not contain retained_claims or citations"
            )
    elif not answer.retained_claims:
        raise ContractValidationError(
            f"Non-abstained answer_outcome '{answer.answer_outcome}' must retain at least one claim"
        )

    claim_ids = [c.claim_id for c in answer.retained_claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ContractValidationError("Duplicate claim_id in retained_claims")
    retained_claim_id_set = set(claim_ids)

    citation_indices = [c.citation_index for c in answer.citations]
    if len(citation_indices) != len(set(citation_indices)):
        raise ContractValidationError("Duplicate citation_index in citations")

    verifications_by_claim = {v.claim_id: v for v in answer.verifications}
    for claim in answer.retained_claims:
        ver = verifications_by_claim.get(claim.claim_id)
        if ver is None or ver.state != "supported" or not ver.evidence_ids_valid:
            raise ContractValidationError(
                f"Retained claim '{claim.claim_id}' is not verified as supported with valid evidence"
            )
        for ev_id in claim.cited_evidence_ids:
            if ev_id not in authorized_evidence_ids:
                raise InvalidEvidenceReferenceError(
                    f"Retained claim '{claim.claim_id}' cites unauthorized evidence_id: {ev_id}"
                )

    for citation in answer.citations:
        if citation.claim_id not in retained_claim_id_set:
            raise ContractValidationError(
                f"Citation {citation.citation_index} references non-retained claim '{citation.claim_id}'"
            )
        ev = citation.evidence
        if ev.evidence_id not in authorized_evidence_ids:
            raise InvalidEvidenceReferenceError(
                f"Citation references unauthorized or unknown evidence_id: {ev.evidence_id}"
            )
        if authorized_document_ids is not None and ev.document_id not in authorized_document_ids:
            raise InvalidEvidenceReferenceError(
                f"Citation references unauthorized document_id: {ev.document_id}"
            )
        if expected_document_versions is not None:
            expected_ver = expected_document_versions.get(ev.document_id)
            if expected_ver is not None and ev.document_version != expected_ver:
                raise InvalidEvidenceReferenceError(
                    f"Citation has mismatched document_version={ev.document_version} "
                    f"for {ev.document_id} (expected {expected_ver})"
                )
        if trusted_evidence_by_id is not None:
            trusted_ev = trusted_evidence_by_id.get(ev.evidence_id)
            if trusted_ev is None or ev != trusted_ev:
                raise InvalidEvidenceReferenceError(
                    f"Citation evidence {ev.evidence_id} does not match trusted server record"
                )
