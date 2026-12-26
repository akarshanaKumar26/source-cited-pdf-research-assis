"""Local, CPU-first Sentence Transformers embedding provider (Phase 3)."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from intelligence.config.settings import EmbeddingConfig
from intelligence.embeddings.provisioning import (
    EXPECTED_EMBEDDING_DIMENSION,
    EXPECTED_MAX_SEQ_LENGTH,
    PINNED_MODEL_REVISION,
    resolve_local_model_snapshot,
)
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError


def validate_embedding_vectors(
    vectors: list[list[float]],
    expected_count: int,
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIMENSION,
    require_normalized: bool = True,
    norm_tol: float = 1e-3,
) -> list[list[float]]:
    """Validate embedding count, dimension, finiteness, and optional L2 normalization."""
    if len(vectors) != expected_count:
        raise ContractValidationError(
            f"Embedding count mismatch: expected {expected_count}, got {len(vectors)}"
        )

    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise ContractValidationError(
                f"Embedding at index {idx} has dimension {len(vec)}, expected {expected_dim}"
            )
        sq_sum = 0.0
        for value in vec:
            if not math.isfinite(value):
                raise ContractValidationError(
                    f"Embedding at index {idx} contains non-finite value"
                )
            sq_sum += value * value

        if require_normalized:
            norm = math.sqrt(sq_sum)
            if norm == 0.0:
                raise ContractValidationError(f"Embedding at index {idx} is a zero vector")
            if abs(norm - 1.0) > norm_tol:
                raise ContractValidationError(
                    f"Embedding at index {idx} is not L2-normalized (norm={norm:.6f})"
                )

    return vectors


def _validate_texts(texts: list[str]) -> None:
    if not isinstance(texts, list):
        raise ContractValidationError("texts must be a list of strings")
    for idx, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ContractValidationError(
                f"Input text at index {idx} must be a non-empty string"
            )


def _default_model_loader(
    model_id: str,
    device: str,
    revision: str,
    model_path: Path | None,
    local_files_only: bool,
) -> Any:
    """Lazy-import SentenceTransformers and load pinned local model weights."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise ProviderUnavailableError(
            "sentence_transformers",
            "sentence-transformers and CPU PyTorch are not installed in this environment.",
        ) from exc

    if model_path is not None:
        if not model_path.is_dir():
            raise ProviderUnavailableError(
                "sentence_transformers",
                f"Configured local model directory does not exist: {model_path}",
            )
        load_target = str(model_path)
    elif local_files_only:
        load_target = str(resolve_local_model_snapshot(model_id=model_id, revision=revision))
    else:
        load_target = model_id

    try:
        return SentenceTransformer(
            load_target,
            device=device,
            local_files_only=local_files_only,
            revision=None if (model_path is not None or local_files_only) else revision,
        )
    except ProviderUnavailableError:
        raise
    except Exception as exc:
        raise ProviderUnavailableError(
            "sentence_transformers",
            f"Failed to initialize embedding model '{model_id}' on device '{device}': {exc}",
        ) from exc


class SentenceTransformersProvider:
    """Production-oriented local embedding provider implementing EmbeddingProvider.

    Features:
    - Lazy model initialization and reuse across calls.
    - CPU execution by default; pinned revision and local_files_only=True by default.
    - Float32, 384-dimensional, finite, L2-normalized outputs.
    - Explicit domain errors on malformed inputs, overlength inputs, or load/inference errors.
    """

    def __init__(
        self,
        *,
        revision: str = PINNED_MODEL_REVISION,
        model_path: Path | None = None,
        local_files_only: bool = True,
        expected_dim: int = EXPECTED_EMBEDDING_DIMENSION,
        max_seq_length: int = EXPECTED_MAX_SEQ_LENGTH,
        model_loader: Callable[[str, str, str, Path | None, bool], Any] | None = None,
    ) -> None:
        self._revision = revision
        self._model_path = model_path
        self._local_files_only = local_files_only
        self._expected_dim = expected_dim
        self._max_seq_length = max_seq_length
        self._model_loader = model_loader or _default_model_loader
        self._model: Any = None
        self._loaded_key: tuple[str, str] | None = None

    @property
    def model_loaded(self) -> bool:
        """Whether the underlying model instance has been initialized."""
        return self._model is not None

    def _get_model(self, config: EmbeddingConfig) -> Any:
        key = (config.model_id, config.device)
        if self._model is None or self._loaded_key != key:
            self._model = self._model_loader(
                config.model_id,
                config.device,
                self._revision,
                self._model_path,
                self._local_files_only,
            )
            self._loaded_key = key
        return self._model

    def _check_sequence_lengths(self, model: Any, texts: list[str]) -> None:
        """Reject overlength inputs instead of silently truncating evidence text."""
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None or not callable(tokenizer):
            return
        for idx, text in enumerate(texts):
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )
            ids = encoded.get("input_ids", []) if isinstance(encoded, dict) else []
            if len(ids) > self._max_seq_length:
                raise ContractValidationError(
                    f"Input text at index {idx} has {len(ids)} tokens (including special tokens), "
                    f"exceeding max_seq_length={self._max_seq_length}; refusing silent truncation."
                )

    def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
        """Embed an ordered list of non-empty texts as float32 normalized vectors."""
        _validate_texts(texts)
        if not texts:
            return []

        model = self._get_model(config)
        self._check_sequence_lengths(model, texts)

        try:
            raw_output = model.encode(
                texts,
                batch_size=config.batch_size,
                normalize_embeddings=config.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise ProviderUnavailableError(
                "sentence_transformers",
                f"Embedding inference failed: {exc}",
            ) from exc

        try:
            import numpy as np

            arr = np.asarray(raw_output, dtype=np.float32)
            if arr.ndim != 2:
                raise ContractValidationError(
                    f"Expected 2D embedding matrix, got shape {arr.shape}"
                )
            vectors = arr.tolist()
        except ContractValidationError:
            raise
        except ImportError:
            # Fallback when numpy is unavailable in lightweight test environments.
            vectors = [[float(v) for v in row] for row in raw_output]

        return validate_embedding_vectors(
            vectors,
            expected_count=len(texts),
            expected_dim=self._expected_dim,
            require_normalized=config.normalize_embeddings,
        )

    def embed_query(self, query_text: str, config: EmbeddingConfig) -> list[float]:
        """Embed a single non-empty query string."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ContractValidationError("query_text must be a non-empty string")
        return self.embed_texts([query_text], config)[0]
