"""Provision and verify only the pinned MiniLM tokenizer.json for CI execution."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
FILENAME = "tokenizer.json"
PINNED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def main() -> None:
    downloaded = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            revision=PINNED_REVISION,
            local_files_only=False,
        )
    )
    actual_sha256 = hashlib.sha256(downloaded.read_bytes()).hexdigest()
    if actual_sha256 != EXPECTED_SHA256:
        raise RuntimeError(
            f"Tokenizer SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual_sha256}"
        )

    # Ensure unpinned local_files_only=True lookup resolves from cache (matches runtime loader).
    cached = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            local_files_only=True,
        )
    )
    if hashlib.sha256(cached.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("Cached local_files_only=True tokenizer does not match pinned SHA-256.")

    print(f"Verified {REPO_ID}/{FILENAME} @ {PINNED_REVISION} (sha256={actual_sha256[:12]}...)")


if __name__ == "__main__":
    main()
