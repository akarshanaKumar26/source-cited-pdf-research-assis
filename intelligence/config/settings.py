"""Configuration models for the reusable intelligence package."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ChunkingConfig(BaseModel):
    """Page-aware chunking parameters validated against embedding model limits."""

    chunking_config_id: str = "page_aware_180_25"
    tokenizer_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    target_tokens: int = Field(default=180, ge=32, le=512)
    overlap_tokens: int = Field(default=25, ge=0, le=128)
    max_model_tokens: int = Field(default=256, ge=64, le=8192)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ChunkingConfig":
        if self.target_tokens > self.max_model_tokens:
            raise ValueError("target_tokens must not exceed max_model_tokens")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be strictly less than target_tokens")
        return self


class EmbeddingConfig(BaseModel):
    """Embedding provider configuration (CPU-first per hardware constraints)."""

    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: Literal["cpu", "cuda"] = "cpu"
    batch_size: int = Field(default=16, ge=1, le=256)
    normalize_embeddings: bool = True


class RetrievalConfig(BaseModel):
    """Dense, sparse, and hybrid retrieval configuration."""

    retrieval_config_id: str = "dense_top5_v1"
    method: Literal["dense", "sparse", "hybrid_rrf"] = "dense"
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int | None = Field(default=None, ge=1)


class ModelProviderConfig(BaseModel):
    """Configurable LLM provider settings (native Ollama by default)."""

    provider_name: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    generator_model_id: str = "qwen3:1.7b"
    fallback_model_id: str = "qwen3:1.7b"
    verifier_model_id: str = "qwen3:4b"
    prompt_version: str = "qa_v1"
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    num_ctx: int = Field(default=2048, ge=512, le=32768)
    num_predict: int = Field(default=512, ge=32, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = Field(default=42)
    think: bool = False


class IntelligenceConfig(BaseModel):
    """Top-level configuration for the shared intelligence pipeline."""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    model_provider: ModelProviderConfig = Field(default_factory=ModelProviderConfig)
