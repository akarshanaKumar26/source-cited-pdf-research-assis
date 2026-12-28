"""Typed effective experiment configuration and freeze-gating (P7-R5-A)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intelligence.config.settings import ChunkingConfig, EmbeddingConfig, ModelProviderConfig
from research.evaluation.schemas import ExtendedExperimentGroup

PartitionName = Literal["dev", "held_out", "regression", "synthetic"]
SuiteName = Literal["ordinary_qa", "adversarial_robustness"]


class RunnerExperimentConfig(BaseModel):
    """Complete effective experiment configuration with deterministic config hashing."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    benchmark_version: str = Field(min_length=1)
    benchmark_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    corpus_manifest_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    partition: PartitionName
    suite: SuiteName = "ordinary_qa"
    configurations: list[ExtendedExperimentGroup] = Field(
        default_factory=lambda: ["A", "B", "C", "D", "E"]
    )
    generator_model_id: str = "qwen3:1.7b"
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    verifier_model_id: str = "cross-encoder/nli-deberta-v3-xsmall"
    verifier_model_revision: str = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
    dense_top_k: int = Field(default=5, ge=1, le=50)
    hybrid_top_k: int = Field(default=5, ge=1, le=50)
    dense_candidate_k: int = Field(default=20, ge=1, le=100)
    sparse_candidate_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    nli_entailment_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nli_contradiction_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)
    num_ctx: int = Field(default=2048, ge=256)
    num_predict: int = Field(default=512, ge=32)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_recovery_attempts: int = Field(default=1, ge=0, le=1)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    model_provider: ModelProviderConfig = Field(default_factory=ModelProviderConfig)
    output_dir: str = Field(default="research/results/default_run", min_length=1)

    @model_validator(mode="after")
    def _validate_unique_configs(self) -> RunnerExperimentConfig:
        if not self.configurations:
            raise ValueError("configurations must contain at least one experiment group")
        if len(set(self.configurations)) != len(self.configurations):
            raise ValueError("configurations must not contain duplicates")
        return self

    def enforce_freeze_gate(self, *, bundle_frozen: bool) -> None:
        """Block held_out execution unless the benchmark bundle is genuinely frozen."""
        if self.partition == "held_out" and not bundle_frozen:
            raise PermissionError(
                "Held-out execution blocked: benchmark bundle is provisional (frozen=False). "
                "Complete human validation and dataset freeze before running held-out experiments."
            )

    def compute_config_hash(self) -> str:
        """Compute deterministic hash excluding output_dir for resume compatibility checks."""
        data = self.model_dump(mode="json")
        data.pop("output_dir", None)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def resolve_output_dir(self, repo_root: Path) -> Path:
        p = Path(self.output_dir)
        return p if p.is_absolute() else (repo_root / p)
