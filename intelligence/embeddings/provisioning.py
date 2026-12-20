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

PINNED_ARTIFACT_SHA256: dict[str, str] = {
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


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


def verify_artifact_checksums(
    snapshot_dir: Path,
    expected_checksums: dict[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    """Verify required local model artifacts exist and match pinned SHA-256 checksums."""
    manifest = compute_artifact_manifest(snapshot_dir)
    expected = PINNED_ARTIFACT_SHA256 if expected_checksums is None else expected_checksums
    for rel_path, expected_sha in expected.items():
        actual_sha = str(manifest[rel_path]["sha256"])
        if actual_sha != expected_sha:
            raise ProviderUnavailableError(
                "embedding_model",
                f"Corrupted or mismatched local model artifact '{rel_path}' (checksum mismatch).",
            )
    return manifest


def provision_embedding_model(
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    revision: str = PINNED_MODEL_REVISION,
) -> tuple[Path, dict[str, dict[str, object]]]:
    """Explicitly download and checksum-verify only the required pinned model artifacts."""
    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=list(REQUIRED_MODEL_FILES),
            local_files_only=False,
        )
    )
    expected = (
        PINNED_ARTIFACT_SHA256
        if (model_id == DEFAULT_EMBEDDING_MODEL_ID and revision == PINNED_MODEL_REVISION)
        else {}
    )
    manifest = verify_artifact_checksums(snapshot_path, expected_checksums=expected)
    return snapshot_path, manifest


def resolve_local_model_snapshot(
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    revision: str = PINNED_MODEL_REVISION,
) -> Path:
    """Resolve and checksum-verify required model artifacts strictly from local cache."""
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

    expected = (
        PINNED_ARTIFACT_SHA256
        if (model_id == DEFAULT_EMBEDDING_MODEL_ID and revision == PINNED_MODEL_REVISION)
        else {}
    )
    verify_artifact_checksums(snapshot_path, expected_checksums=expected)
    return snapshot_path
