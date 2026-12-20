"""Reproducible research configuration and dataset manifest models (Phase 1)."""

from typing import Literal

from pydantic import BaseModel, Field

from intelligence.config.settings import ChunkingConfig, ModelProviderConfig, RetrievalConfig

ExperimentGroup = Literal["A", "B", "C", "D"]


class DatasetDocumentEntry(BaseModel):
    """Single document entry in a dataset manifest (no copyrighted content committed)."""

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    page_count: int = Field(ge=1)


class DatasetManifest(BaseModel):
    """Versioned dataset manifest for reproducible evaluation."""

    dataset_version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    documents: list[DatasetDocumentEntry] = Field(default_factory=list)
    question_count: int = Field(ge=0)


class EvaluationMetricConfig(BaseModel):
    """Metrics to compute across experiment groups A-D."""

    metrics: list[str] = Field(
        default_factory=lambda: [
            "evidence_recall_at_k",
            "answer_correctness",
            "answer_completeness",
            "citation_support_rate",
            "citation_coverage",
            "unsupported_claim_rate",
            "abstention_precision",
            "abstention_recall",
            "false_abstention_rate",
            "answer_coverage",
            "response_latency_ms",
            "verification_overhead_ms",
        ]
    )


class ResearchExperimentConfig(BaseModel):
    """Reproducible experiment configuration for Groups A-D."""

    experiment_id: str = Field(min_length=1)
    experiment_group: ExperimentGroup
    dataset_version: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    enable_verification: bool
    allow_abstention: bool
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    model_provider: ModelProviderConfig = Field(default_factory=ModelProviderConfig)
    evaluation: EvaluationMetricConfig = Field(default_factory=EvaluationMetricConfig)
