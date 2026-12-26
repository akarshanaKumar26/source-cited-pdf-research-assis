"""Offline NLI model provisioning and artifact checksum verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

from intelligence.pipeline.errors import ProviderUnavailableError

PINNED_NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
PINNED_NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
NLI_LICENSE = "apache-2.0"

# Safe artifact set (uses model.safetensors, excludes pytorch_model.bin).
REQUIRED_NLI_FILES: tuple[str, ...] = (
    "added_tokens.json",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
)

# Populated upon explicit provisioning of the pinned NLI snapshot.
PINNED_NLI_ARTIFACT_SHA256: dict[str, str] = {
    "added_tokens.json": "a4b6bfe668f2b3cf6f0cd535e98a0663d2d0d4a4a15f13075ad3597d33985a23",
    "config.json": "8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342",
    "model.safetensors": "4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9",
    "special_tokens_map.json": "ed7c099c988dbb414b18a6980d20cb57b91b7cd119f6f6941eb364b0e892e712",
    "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    "tokenizer_config.json": "f3eecd07c370ef0bf7dd3780d3cd68cf9c8b00c267e21a208ddcd8f82bfec1a6",
}


def verify_nli_artifacts(
    snapshot_dir: Path,
    expected_sha256: dict[str, str] | None = None,
) -> dict[str, str]:
    """Verify all required NLI model files exist and match pinned SHA-256 digests."""
    if not snapshot_dir.is_dir():
        raise ProviderUnavailableError(
            "nli_verifier", f"NLI model snapshot directory not found: {snapshot_dir}"
        )

    digests = PINNED_NLI_ARTIFACT_SHA256 if expected_sha256 is None else expected_sha256
    actual: dict[str, str] = {}
    for rel in REQUIRED_NLI_FILES:
        file_path = snapshot_dir / rel
        if not file_path.is_file():
            raise ProviderUnavailableError(
                "nli_verifier", f"Missing required NLI artifact '{rel}' in {snapshot_dir}"
            )
        sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
        expected = digests.get(rel)
        if expected is not None and sha != expected:
            raise ProviderUnavailableError(
                "nli_verifier",
                f"SHA-256 mismatch for NLI artifact '{rel}': expected {expected}, got {sha}",
            )
        actual[rel] = sha
    return actual


def resolve_local_nli_snapshot(
    model_id: str = PINNED_NLI_MODEL_ID,
    revision: str = PINNED_NLI_REVISION,
    *,
    local_files_only: bool = True,
) -> Path:
    """Resolve and verify local NLI model snapshot without downloading during offline inference."""
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise ProviderUnavailableError("nli_verifier", "huggingface_hub is unavailable.") from exc

    try:
        snapshot_path = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                allow_patterns=list(REQUIRED_NLI_FILES),
                local_files_only=local_files_only,
            )
        )
    except Exception as exc:
        raise ProviderUnavailableError(
            "nli_verifier",
            f"NLI model '{model_id}' @ {revision} is not cached locally for offline execution.",
        ) from exc

    if model_id == PINNED_NLI_MODEL_ID and revision == PINNED_NLI_REVISION:
        verify_nli_artifacts(snapshot_path)
    return snapshot_path


def provision_nli_model(
    model_id: str = PINNED_NLI_MODEL_ID,
    revision: str = PINNED_NLI_REVISION,
) -> tuple[Path, dict[str, str]]:
    """Explicitly download and checksum-verify the pinned NLI safetensors snapshot."""
    snapshot_path = resolve_local_nli_snapshot(
        model_id=model_id,
        revision=revision,
        local_files_only=False,
    )
    digests = verify_nli_artifacts(snapshot_path)
    return snapshot_path, digests
