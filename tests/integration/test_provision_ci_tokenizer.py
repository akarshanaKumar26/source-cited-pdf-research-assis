"""Focused tests for CI MiniLM tokenizer provisioning verification."""

import hashlib
from pathlib import Path

import pytest

from scripts.validation.provision_ci_tokenizer import (
    EXPECTED_SHA256,
    PINNED_REVISION,
    provision_tokenizer,
    verify_sha256,
)


def test_verify_sha256_rejects_missing_and_mismatched_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(RuntimeError, match="not found"):
        verify_sha256(missing)

    corrupted = tmp_path / "tokenizer.json"
    corrupted.write_bytes(b"corrupted-tokenizer-payload")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_sha256(corrupted)


def test_provision_tokenizer_verifies_pinned_and_default_offline_cache(tmp_path: Path) -> None:
    payload = b'{"model": "synthetic-minilm-tokenizer"}'
    expected_digest = hashlib.sha256(payload).hexdigest()
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_bytes(payload)

    calls: list[tuple[str | None, bool]] = []

    def _fake_downloader(
        *,
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> Path:
        calls.append((revision, local_files_only))
        return tok_file

    resolved, digest = provision_tokenizer(
        expected_sha256=expected_digest,
        downloader=_fake_downloader,
    )
    assert resolved == tok_file
    assert digest == expected_digest
    assert calls == [
        (PINNED_REVISION, False),
        (None, False),
        (PINNED_REVISION, True),
        (None, True),
    ]


def test_provision_tokenizer_rejects_checksum_mismatch_during_download(tmp_path: Path) -> None:
    bad_file = tmp_path / "tokenizer.json"
    bad_file.write_bytes(b"unexpected-content")

    def _bad_downloader(**kwargs) -> Path:
        return bad_file

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        provision_tokenizer(
            expected_sha256=EXPECTED_SHA256,
            downloader=_bad_downloader,
        )
