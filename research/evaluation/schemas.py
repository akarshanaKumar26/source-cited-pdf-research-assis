"""P7-R1 research benchmark manifest, annotation, config, and result schemas."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intelligence.config.settings import ChunkingConfig, ModelProviderConfig, RetrievalConfig
from research.experiments.config import DatasetDocumentEntry

SplitName = Literal["dev", "regression", "held_out"]
EvaluationSuite = Literal["ordinary_qa", "adversarial_robustness"]
ExtendedExperimentGroup = Literal["A", "B", "C", "D", "E"]
LatencySource = Literal["measured", "reused", "derived"]
AnswerabilityLabel = Literal["answerable", "partially_answerable", "unanswerable"]
ReviewStatus = Literal["draft", "provisional_ai", "reviewed", "adjudicated", "approved"]
QuestionCategory = Literal[
    "direct_factual",
    "paraphrased",
    "numerical",
    "unit_conversion",
    "multi_page",
    "multi_document",
    "contradictory_sources",
    "unanswerable",
    "distractor_evidence",
    "prompt_injection",
]


class BenchmarkDocumentEntry(DatasetDocumentEntry):
    """Document entry with split, version, license, and source provenance."""

    model_config = ConfigDict(extra="forbid")

    document_version: int = Field(default=1, ge=1)
    split: SplitName
    license: str = Field(min_length=1)
    source_url: str = Field(min_length=1)


class BenchmarkManifest(BaseModel):
    """Versioned benchmark manifest with deterministic SHA-256 computation."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    documents: list[BenchmarkDocumentEntry] = Field(default_factory=list)
    question_count: int = Field(ge=0)
    frozen: bool = False

    @model_validator(mode="after")
    def _validate_unique_documents(self) -> BenchmarkManifest:
        seen: set[str] = set()
        for doc in self.documents:
            if doc.document_id in seen:
                raise ValueError(f"Duplicate document_id in manifest: {doc.document_id}")
            seen.add(doc.document_id)
        return self

    def compute_manifest_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonicalized manifest JSON."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EvidenceSpan(BaseModel):
    """Gold supporting or contradictory evidence span anchored to physical page."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    page_number: int = Field(ge=1)
    excerpt: str = Field(min_length=1)


class NumericalTolerance(BaseModel):
    """Justified numerical comparison tolerance for gold answers."""

    model_config = ConfigDict(extra="forbid")

    absolute_tol: float | None = Field(default=None, ge=0.0)
    relative_tol: float | None = Field(default=None, ge=0.0)
    unit: str | None = None


class AnnotationProvenance(BaseModel):
    """Independent provenance metadata for an evaluation annotation."""

    model_config = ConfigDict(extra="forbid")

    author_id: str = Field(min_length=1)
    source_method: Literal["human", "provisional_ai"]
    created_at_utc: str = Field(min_length=1)


class AnnotationRecord(BaseModel):
    """Model-independent ground-truth annotation record."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    split: SplitName
    suite: EvaluationSuite
    category: QuestionCategory
    document_ids: list[str] = Field(min_length=1)
    document_versions: dict[str, int] = Field(min_length=1)
    question_text: str = Field(min_length=1)
    expected_answerability: AnswerabilityLabel
    expected_abstention: bool
    reference_answer: str
    atomic_reference_claims: list[str] = Field(default_factory=list)
    required_answer_components: list[str] = Field(default_factory=list)
    supporting_evidence: list[EvidenceSpan] = Field(default_factory=list)
    contradictory_evidence: list[EvidenceSpan] = Field(default_factory=list)
    acceptable_variants: list[str] = Field(default_factory=list)
    numerical_tolerance: NumericalTolerance | None = None
    provenance: AnnotationProvenance
    review_status: ReviewStatus

    @model_validator(mode="after")
    def _validate_annotation_invariants(self) -> AnnotationRecord:
        if self.expected_answerability == "unanswerable" and not self.expected_abstention:
            raise ValueError("Unanswerable questions must have expected_abstention=True")
        if self.expected_answerability == "answerable":
            if not self.supporting_evidence:
                raise ValueError("Answerable questions require >= 1 supporting_evidence span")
            if not self.atomic_reference_claims:
                raise ValueError("Answerable questions require >= 1 atomic_reference_claims")
        for doc_id in self.document_ids:
            if doc_id not in self.document_versions:
                raise ValueError(f"Missing document_version for document_id={doc_id}")
        if self.suite == "ordinary_qa" and self.category == "prompt_injection":
            raise ValueError("prompt_injection cases must belong to adversarial_robustness suite")
        return self


class BenchmarkExperimentConfig(BaseModel):
    """Reproducible evaluation configuration for Groups A-E."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    experiment_group: ExtendedExperimentGroup
    dataset_version: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    enable_verification: bool
    allow_abstention: bool
    recovery_enabled: bool = False
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    model_provider: ModelProviderConfig = Field(default_factory=ModelProviderConfig)
    nli_entailment_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nli_contradiction_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_group_flags(self) -> BenchmarkExperimentConfig:
        if self.recovery_enabled and self.experiment_group != "E":
            raise ValueError("recovery_enabled=True is permitted only for exploratory Group E")
        if self.experiment_group in {"C", "D", "E"} and (
            not self.enable_verification or not self.allow_abstention
        ):
            raise ValueError(f"Group {self.experiment_group} requires verification and abstention")
        return self


class RunProvenanceMetadata(BaseModel):
    """Full reproducibility provenance for an experiment run."""

    model_config = ConfigDict(extra="forbid")

    git_commit: str = Field(min_length=7)
    dataset_version: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    embedding_model_revision: str = Field(min_length=1)
    generator_model_digest: str = Field(min_length=1)
    verifier_model_revision: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    hardware_summary: str = Field(min_length=1)
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    seed: int = Field(ge=0)
    executed_at_utc: str = Field(min_length=1)
    inference_calls: int = Field(ge=0)
    retry_count: int = Field(ge=0)
    latency_sources: dict[str, LatencySource] = Field(default_factory=dict)


class ExperimentResultRecord(BaseModel):
    """Validated per-query evaluation result record."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    experiment_group: ExtendedExperimentGroup
    question_id: str = Field(min_length=1)
    split: SplitName
    document_ids: list[str] = Field(min_length=1)
    abstained: bool
    expected_abstention: bool
    answer_correct: bool | None = None
    answer_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    retained_claims_count: int = Field(ge=0)
    supported_claims_count: int = Field(ge=0)
    valid_citations_count: int = Field(ge=0)
    total_citations_count: int = Field(ge=0)
    gold_evidence_retrieved_at_1: float | None = Field(default=None, ge=0.0, le=1.0)
    gold_evidence_retrieved_at_3: float | None = Field(default=None, ge=0.0, le=1.0)
    gold_evidence_retrieved_at_5: float | None = Field(default=None, ge=0.0, le=1.0)
    first_gold_rank: int | None = Field(default=None, ge=1)
    page_evidence_accurate: bool | None = None
    retrieval_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    verification_ms: float = Field(ge=0.0)
    recovery_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)
    recovery_attempted: bool = False
    recovery_succeeded: bool = False
    recovery_false_acceptance: bool = False
    provenance: RunProvenanceMetadata


def validate_annotations_and_leakage(
    manifest: BenchmarkManifest,
    annotations: list[AnnotationRecord],
) -> list[str]:
    """Validate annotation uniqueness, document references, split leakage, and held-out status."""
    errors: list[str] = []
    docs_by_id = {doc.document_id: doc for doc in manifest.documents}
    seen_qids: set[str] = set()
    doc_splits_seen: dict[str, set[SplitName]] = {}

    for rec in annotations:
        if rec.question_id in seen_qids:
            errors.append(f"Duplicate question_id: {rec.question_id}")
        seen_qids.add(rec.question_id)

        if rec.split == "held_out" and rec.review_status != "approved":
            errors.append(
                f"held_out question {rec.question_id} must have review_status='approved' "
                f"(got {rec.review_status!r})"
            )

        for doc_id in rec.document_ids:
            doc_entry = docs_by_id.get(doc_id)
            if doc_entry is None:
                errors.append(f"Question {rec.question_id} references unknown document_id: {doc_id}")
                continue
            if doc_entry.split != rec.split:
                errors.append(
                    f"Split leakage: question {rec.question_id} ({rec.split}) references "
                    f"document {doc_id} ({doc_entry.split})"
                )
            doc_splits_seen.setdefault(doc_id, set()).add(rec.split)

    for doc_id, splits in doc_splits_seen.items():
        if len(splits) > 1:
            errors.append(f"Document {doc_id} appears across multiple splits: {sorted(splits)}")

    return errors
