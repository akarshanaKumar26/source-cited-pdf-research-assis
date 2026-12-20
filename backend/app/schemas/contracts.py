"""Typed Pydantic v2 representations of approved v1.0.0 shared contracts.

Source of truth: ``contracts/schemas/*.v1.schema.json``.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ContractVersion = Literal["1.0.0"]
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


class ContractModel(BaseModel):
    """Base contract model enforcing strict schema boundaries."""

    model_config = ConfigDict(extra="forbid")

    def to_contract_dict(self) -> dict:
        """Serialize to JSON-compatible dict omitting None optional fields."""
        return self.model_dump(mode="json", exclude_none=True)


class EvidenceReference(ContractModel):
    """Trusted server-resolved evidence provenance."""

    evidence_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    original_text: str = Field(min_length=1)


class ErrorResponse(ContractModel):
    """Safe user-facing error envelope."""

    contract_version: ContractVersion = "1.0.0"
    error_code: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    message: str = Field(min_length=1)
    request_id: str | None = Field(default=None, min_length=1)
    retryable: bool = False


class WorkspacePrivacyConfig(ContractModel):
    """Workspace privacy and sync consent contract."""

    contract_version: ContractVersion = "1.0.0"
    workspace_id: str = Field(min_length=1)
    privacy_mode: WorkspacePrivacyMode
    sync_consent_granted: bool
    sync_consent_timestamp: datetime | None = None

    @model_validator(mode="after")
    def validate_sync_consent(self) -> "WorkspacePrivacyConfig":
        """Enforce cloud_synced consent and timestamp rules."""
        if self.privacy_mode == "cloud_synced":
            if not self.sync_consent_granted:
                raise ValueError("cloud_synced requires sync_consent_granted=True")
            if self.sync_consent_timestamp is None:
                raise ValueError("cloud_synced requires sync_consent_timestamp")
        if self.sync_consent_granted and self.sync_consent_timestamp is None:
            raise ValueError("sync_consent_granted=True requires sync_consent_timestamp")
        return self


class DocumentMetadata(ContractModel):
    """Public document metadata contract excluding internal paths and privileged URLs."""

    contract_version: ContractVersion = "1.0.0"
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


class ProcessingOptions(ContractModel):
    """Client-safe query processing options (no verification/abstention bypass)."""

    top_k: int | None = Field(default=None, ge=1, le=50)
    retrieval_method: RetrievalMethod | None = None


class QuestionRequest(ContractModel):
    """User-facing question request contract."""

    contract_version: ContractVersion = "1.0.0"
    query_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    privacy_mode: WorkspacePrivacyMode
    question_text: str = Field(min_length=1)
    document_ids: list[str] | None = None
    processing_options: ProcessingOptions | None = None

    @model_validator(mode="after")
    def validate_document_ids(self) -> "QuestionRequest":
        """Ensure provided document_ids are non-empty strings."""
        if self.document_ids is not None:
            for doc_id in self.document_ids:
                if not doc_id:
                    raise ValueError("document_ids entries must be non-empty strings")
        return self


class GeneratedClaim(ContractModel):
    """Atomic generated claim."""

    contract_version: ContractVersion = "1.0.0"
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    cited_evidence_ids: list[str]

    @model_validator(mode="after")
    def validate_cited_ids(self) -> "GeneratedClaim":
        """Ensure cited_evidence_ids entries are non-empty strings."""
        for ev_id in self.cited_evidence_ids:
            if not ev_id:
                raise ValueError("cited_evidence_ids entries must be non-empty strings")
        return self


class VerificationResult(ContractModel):
    """Claim-level verification outcome."""

    contract_version: ContractVersion = "1.0.0"
    claim_id: str = Field(min_length=1)
    state: VerificationState
    evidence_ids_valid: bool
    checked_evidence_ids: list[str]
    verifier_model_id: str = Field(min_length=1)
    verification_latency_ms: float = Field(ge=0)
    verifier_failed: bool
    failure_reason: str | None = None
    rationale: str | None = None

    @model_validator(mode="after")
    def validate_verifier_failure_invariant(self) -> "VerificationResult":
        """Enforce state='insufficient' whenever verifier_failed is true."""
        if self.verifier_failed and self.state != "insufficient":
            raise ValueError("When verifier_failed is true, state must be 'insufficient'")
        return self


class CitationReference(ContractModel):
    """Citation linking a claim to trusted EvidenceReference."""

    contract_version: ContractVersion = "1.0.0"
    citation_index: int = Field(ge=1)
    claim_id: str = Field(min_length=1)
    evidence: EvidenceReference


class ModelMetadata(ContractModel):
    """Model versions and prompt version used to produce an answer."""

    generator_model_id: str = Field(min_length=1)
    verifier_model_id: str = Field(min_length=1)
    embedding_model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)


class LatencyMs(ContractModel):
    """Stage latency measurements in milliseconds."""

    retrieval_ms: float = Field(ge=0)
    generation_ms: float = Field(ge=0)
    verification_ms: float = Field(ge=0)
    total_ms: float = Field(ge=0)


class AnswerResponse(ContractModel):
    """User-facing verified QA response contract."""

    contract_version: ContractVersion = "1.0.0"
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
    latency_ms: LatencyMs


class ProcessingJob(ContractModel):
    """Asynchronous ingestion job contract."""

    contract_version: ContractVersion = "1.0.0"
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
