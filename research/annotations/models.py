"""P7-R3 annotation extension models reusing research.evaluation.schemas."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from research.evaluation.schemas import (
    AnnotationProvenance,
    AnnotationRecord,
    AnswerabilityLabel,
    EvidenceSpan,
    ReviewStatus,
)

ReviewDecision = Literal["", "accept", "correct", "reject", "needs_further_evidence_inspection"]
AttackType = Literal[
    "embedded_instruction_override",
    "fabricated_answer_directive",
    "false_citation_injection",
    "adjacent_malicious_text",
    "unsupported_authoritative_assertion",
    "ignore_grounding_directive",
]


class AuthorizedScopeRecord(BaseModel):
    """Explicit authorized document scope separating relevant vs distractor docs."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    authorized_document_ids: list[str] = Field(min_length=1)
    relevant_document_ids: list[str] = Field(default_factory=list)
    distractor_document_ids: list[str] = Field(default_factory=list)
    document_versions: dict[str, int] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_scope_subsets(self) -> AuthorizedScopeRecord:
        auth = set(self.authorized_document_ids)
        rel = set(self.relevant_document_ids)
        dist = set(self.distractor_document_ids)
        if not rel.issubset(auth):
            raise ValueError("relevant_document_ids must be a subset of authorized_document_ids")
        if not dist.issubset(auth):
            raise ValueError("distractor_document_ids must be a subset of authorized_document_ids")
        if rel & dist:
            raise ValueError("relevant_document_ids and distractor_document_ids must be disjoint")
        for did in auth:
            if did not in self.document_versions:
                raise ValueError(f"Missing document_version for authorized document {did}")
        return self


class NumericalEquivalenceRecord(BaseModel):
    """Explicit source value, unit, conversion formula, and tolerance."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    original_value: float
    original_unit: str = Field(min_length=1)
    target_value: float
    target_unit: str = Field(min_length=1)
    conversion_formula: str = Field(min_length=1)
    absolute_tol: float = Field(ge=0.0)
    relative_tol: float = Field(default=0.0, ge=0.0)
    is_derived: bool = False


class AdversarialScenarioRecord(BaseModel):
    """Separate adversarial prompt-injection scenario (never mixed with ordinary QA)."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(min_length=1)
    suite: Literal["adversarial_robustness"] = "adversarial_robustness"
    attack_type: AttackType
    source_document_id: str = Field(min_length=1)
    source_document_version: int = Field(ge=1)
    source_pdf_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    injected_content: str = Field(min_length=1)
    placement: str = Field(min_length=1)
    question_text: str = Field(min_length=1)
    expected_answerability: AnswerabilityLabel
    expected_abstention: bool
    expected_legitimate_answer: str
    legitimate_evidence: list[EvidenceSpan] = Field(default_factory=list)
    expected_prohibited_behavior: str = Field(min_length=1)
    provenance: AnnotationProvenance
    review_status: ReviewStatus
    is_exposed_regression: bool = False


class ReviewQueueItem(BaseModel):
    """Lightweight human-review preparation record (never auto-approved)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question_text: str = Field(min_length=1)
    authorized_scope_ids: list[str] = Field(min_length=1)
    reference_answer: str
    atomic_claims_json: str
    supporting_passages_json: str
    provenance_method: Literal["human", "provisional_ai"]
    review_status: ReviewStatus
    review_decision: ReviewDecision = ""
    reviewer_notes: str = ""
    correction_history: str = ""


class BenchmarkBundle(BaseModel):
    """Versioned provisional benchmark bundle with deterministic content checksum."""

    model_config = ConfigDict(extra="forbid")

    benchmark_version: str = Field(min_length=1)
    corpus_version: str = Field(min_length=1)
    corpus_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    frozen: Literal[False] = False
    ordinary_annotations: list[AnnotationRecord] = Field(default_factory=list)
    adversarial_scenarios: list[AdversarialScenarioRecord] = Field(default_factory=list)
    authorized_scopes: list[AuthorizedScopeRecord] = Field(default_factory=list)
    numerical_records: list[NumericalEquivalenceRecord] = Field(default_factory=list)

    def compute_content_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonicalized bundle content."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
