"""Page-aware, MiniLM-compatible token chunker with deterministic offsets."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from intelligence.config.settings import ChunkingConfig
from intelligence.pipeline.contracts import PageExtraction, TextChunk
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError

DEFAULT_TOKENIZER_REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def load_minilm_tokenizer(
    tokenizer_id: str,
    *,
    tokenizer_path: Path | None = None,
    revision: str = PINNED_TOKENIZER_REVISION,
    expected_sha256: str | None = None,
    local_files_only: bool = True,
) -> Tokenizer:
    """Load a HuggingFace tokenizer.json without loading PyTorch or embedding weights."""
    if tokenizer_path is not None:
        if not tokenizer_path.is_file():
            raise ProviderUnavailableError("tokenizer", f"Tokenizer file not found: {tokenizer_path}")
        return Tokenizer.from_file(str(tokenizer_path))

    try:
        resolved = hf_hub_download(
            repo_id=tokenizer_id,
            filename="tokenizer.json",
            revision=revision,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise ProviderUnavailableError(
            "tokenizer",
            "Tokenizer assets not cached locally; run initial tokenizer download before offline use.",
        ) from exc

    digest_to_check = expected_sha256
    if (
        digest_to_check is None
        and tokenizer_id == DEFAULT_TOKENIZER_REPO_ID
        and revision == PINNED_TOKENIZER_REVISION
    ):
        digest_to_check = EXPECTED_TOKENIZER_SHA256

    if digest_to_check is not None:
        actual_sha256 = hashlib.sha256(Path(resolved).read_bytes()).hexdigest()
        if actual_sha256 != digest_to_check:
            raise ProviderUnavailableError(
                "tokenizer",
                f"Tokenizer SHA-256 mismatch: expected {digest_to_check}, got {actual_sha256}",
            )

    return Tokenizer.from_file(resolved)


class MiniLMTokenChunker:
    """Splits normalized PageExtraction objects into page-bound TextChunk records.

    Special-token handling:
    - Reserves 2 token positions for [CLS] and [SEP] when enforcing max_model_tokens.
    - Encodes page text with add_special_tokens=False so char_start/char_end map
      directly to indices in PageExtraction.normalized_text.
    """

    def __init__(
        self,
        *,
        tokenizer: Tokenizer | None = None,
        tokenizer_path: Path | None = None,
        local_files_only: bool = True,
    ) -> None:
        self._tokenizer = tokenizer
        self._tokenizer_path = tokenizer_path
        self._local_files_only = local_files_only

    def _get_tokenizer(self, config: ChunkingConfig) -> Tokenizer:
        if self._tokenizer is None:
            self._tokenizer = load_minilm_tokenizer(
                config.tokenizer_id,
                tokenizer_path=self._tokenizer_path,
                local_files_only=self._local_files_only,
            )
        # Disable built-in truncation/padding (e.g. MiniLM tokenizer.json defaults to 128)
        # so full pages are tokenized before sliding-window chunking.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        return self._tokenizer

    def chunk_pages(
        self,
        pages: list[PageExtraction],
        config: ChunkingConfig,
    ) -> list[TextChunk]:
        """Chunk normalized pages deterministically without crossing page boundaries."""
        tokenizer = self._get_tokenizer(config)
        # Reserve 2 positions for [CLS] and [SEP] added during embedding inference.
        effective_max = max(1, config.max_model_tokens - 2)
        window_size = min(config.target_tokens, effective_max)
        step = max(1, window_size - config.overlap_tokens)

        chunks: list[TextChunk] = []
        for page in pages:
            text = page.normalized_text
            if not text or not text.strip():
                continue

            encoding = tokenizer.encode(text, add_special_tokens=False)
            offsets = [
                (start, end)
                for start, end in encoding.offsets
                if end > start
            ]
            if not offsets:
                continue

            total_tokens = len(offsets)
            start_idx = 0
            page_chunk_idx = 0

            while start_idx < total_tokens:
                end_idx = min(start_idx + window_size, total_tokens)
                char_start = offsets[start_idx][0]
                char_end = offsets[end_idx - 1][1]
                chunk_text = text[char_start:char_end]

                # Independently verify emitted chunk token count with special tokens reserved.
                actual_tokens = len(tokenizer.encode(chunk_text, add_special_tokens=False).ids)
                while actual_tokens > effective_max and end_idx > start_idx + 1:
                    end_idx -= 1
                    char_end = offsets[end_idx - 1][1]
                    chunk_text = text[char_start:char_end]
                    actual_tokens = len(
                        tokenizer.encode(chunk_text, add_special_tokens=False).ids
                    )

                if chunk_text.strip() and actual_tokens > 0:
                    if char_end < char_start:
                        raise ContractValidationError("Chunk offsets inverted")
                    chunks.append(
                        TextChunk(
                            chunk_id=(
                                f"chk_{page.document_id}_v{page.document_version}"
                                f"_p{page.page_number}_{page_chunk_idx}"
                            ),
                            document_id=page.document_id,
                            document_version=page.document_version,
                            page_number=page.page_number,
                            chunk_index=page_chunk_idx,
                            text=chunk_text,
                            token_count=actual_tokens,
                            tokenizer_id=config.tokenizer_id,
                            chunking_config_id=config.chunking_config_id,
                            char_start=char_start,
                            char_end=char_end,
                        )
                    )
                    page_chunk_idx += 1

                if end_idx >= total_tokens:
                    break
                next_start = start_idx + step
                if next_start >= end_idx and end_idx < total_tokens:
                    # Ensure forward progress even if effective_max shrunk end_idx.
                    next_start = max(start_idx + 1, end_idx - config.overlap_tokens)
                start_idx = next_start

        return chunks
