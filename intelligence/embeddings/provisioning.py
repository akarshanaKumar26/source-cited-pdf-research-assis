"""Explicit model provisioning and local artifact verification for all-MiniLM-L6-v2."""

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

from intelligence.pipeline.errors import ProviderUnavailableError

DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_EMBEDDING_DIMENSION = 384
EXPECTED_MAX_SEQ_LENGTH = 256

# Minimal required Sentence Transformers + safetensors + tokenizer files
# (excludes duplicate pytorch_model.bin, TF, ONNX, OpenVINO, and Rust artifacts).
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "modules.json",
    "config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


def compute_artifact_manifest(snapshot_dir: Path) -> dict[str, dict[str, object]]:
    """Compute SHA-256 checksums and byte sizes for required model artifacts."""
    manifest: dict[str, dict[str, object]] = {}
    for rel_path in REQUIRED_MODEL_FILES:
        file_path = snapshot_dir / rel_path
        if not file_path.is_file():
            raise ProviderUnavailableError(
                "embedding_model",
                f"Required local model artifact missing: {rel_path}",
            )
        data = file_path.read_bytes()
        manifest[rel_path] = {
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return manifest


def provision_embedding_model(
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    revision: str = PINNED_MODEL_REVISION,
) -> tuple[Path, dict[str, dict[str, object]]]:
    """Explicitly download only the required pinned model artifacts for offline use."""
    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=list(REQUIRED_MODEL_FILES),
            local_files_only=False,
        )
    )
    manifest = compute_artifact_manifest(snapshot_path)
    return snapshot_path, manifest


def resolve_local_model_snapshot(
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    revision: str = PINNED_MODEL_REVISION,
) -> Path:
    """Resolve and verify required model artifacts strictly from the local cache."""
    try:
        snapshot_path = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                allow_patterns=list(REQUIRED_MODEL_FILES),
                local_files_only=True,
            )
        )
    except Exception as exc:
        raise ProviderUnavailableError(
            "embedding_model",
            (
                f"Local model artifacts for '{model_id}' @ '{revision}' are not cached. "
                "Run explicit model provisioning before offline execution."
            ),
        ) from exc

    compute_artifact_manifest(snapshot_path)
    return snapshot_path
