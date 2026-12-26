"""Provision and verify only the pinned MiniLM tokenizer.json for CI execution."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
FILENAME = "tokenizer.json"
PINNED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def verify_sha256(path: Path, expected_sha256: str = EXPECTED_SHA256) -> str:
    """Verify file existence and SHA-256 digest."""
    if not path.is_file():
        raise RuntimeError(f"Tokenizer artifact not found at expected path: {path}")
    actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Tokenizer SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    return actual_sha256


def provision_tokenizer(
    *,
    repo_id: str = REPO_ID,
    filename: str = FILENAME,
    revision: str = PINNED_REVISION,
    expected_sha256: str = EXPECTED_SHA256,
    downloader: Callable[..., str | Path] = hf_hub_download,
) -> tuple[Path, str]:
    """Download, checksum-verify, and validate offline cache resolution for tokenizer.json."""
    # 1. Provision the exact pinned revision while network access is permitted.
    pinned_path = Path(
        downloader(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=False,
        )
    )
    actual_sha256 = verify_sha256(pinned_path, expected_sha256)

    # 2. Populate the default ref ('main') in the Hugging Face cache using the supported API
    #    so runtime loaders calling hf_hub_download(..., local_files_only=True) without an
    #    explicit revision resolve on fresh runners, and verify it matches the pinned digest.
    default_ref_path = Path(
        downloader(
            repo_id=repo_id,
            filename=filename,
            local_files_only=False,
        )
    )
    verify_sha256(default_ref_path, expected_sha256)

    # 3. Confirm both pinned and default local_files_only=True lookups resolve from disk cache.
    cached_pinned = Path(
        downloader(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=True,
        )
    )
    verify_sha256(cached_pinned, expected_sha256)

    cached_default = Path(
        downloader(
            repo_id=repo_id,
            filename=filename,
            local_files_only=True,
        )
    )
    verify_sha256(cached_default, expected_sha256)

    return cached_pinned, actual_sha256


def main() -> None:
    _, actual_sha256 = provision_tokenizer()
    print(f"Verified {REPO_ID}/{FILENAME} @ {PINNED_REVISION} (sha256={actual_sha256[:12]}...)")


if __name__ == "__main__":
    main()
