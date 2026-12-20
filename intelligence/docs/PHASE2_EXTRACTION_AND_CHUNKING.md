# Phase 2: Real PDF Extraction, Normalization & Token-Aware Chunking (`intelligence/`)

## 1. Extraction Provider Design (`intelligence/ingestion/pymupdf_extractor.py`)

- **Class:** `PyMuPDFExtractor` implementing `PDFExtractor`.
- **Capabilities:** Extracts 1-based physical page text via `pymupdf` (`page.get_text("text")`), detects empty pages (`is_empty_text`), and flags empty pages containing embedded images as `suspected_scanned=True` (explicitly heuristic; OCR is deferred).
- **Safety & Error Handling:** Never executes embedded PDF JavaScript or attachments. Raises `ExtractionError` on missing files, malformed/corrupted PDFs, encrypted/password-protected PDFs, and zero-page PDFs.

## 2. PyMuPDF Licensing Findings

- **Installed Version:** `pymupdf==1.28.2` (Python `3.12.10`).
- **License:** **AGPLv3** (with commercial licensing available from Artifex).
- **Implications:** Suitable for local academic/research prototype execution. Before public SaaS/product distribution or closed-source deployment, the project owners must make a formal licensing decision (purchase a commercial PyMuPDF license, comply with AGPLv3 source disclosure, or evaluate a permissive-licensed fallback extractor).

## 3. Deterministic Text Normalization (`intelligence/preprocessing/normalizer.py`)

`DeterministicTextNormalizer` / `normalize_text()` applies non-destructive rules:
1. Unicode `NFC` normalization.
2. `\r\n` and `\r` -> `\n`.
3. `\u00a0` (NBSP) -> ASCII space.
4. Preserves Unicode joiners/non-joiners (`U+200C`, `U+200D`), `U+200B`, `U+FEFF`, combining characters, multilingual scripts, punctuation, and symbols.
5. Horizontal whitespace (`[ \t\f\v]+`) collapsed to `" "` per line; line ends trimmed.
6. `3+` consecutive newlines collapsed to `\n\n`; leading/trailing page whitespace stripped.
Case, punctuation, numbers, and symbols are preserved to maintain exact evidence meaning.

## 4. Offset & Evidence Identifier Semantics

- **Offset Semantics:** `TextChunk.char_start` and `TextChunk.char_end` are 0-based character indices into **`PageExtraction.normalized_text`** (`page.normalized_text[chunk.char_start:chunk.char_end] == chunk.text`).
- **Chunk IDs:** `chk_{document_id}_v{document_version}_p{page_number}_{chunk_index}`.
- **Evidence IDs (`intelligence/citations/evidence_ids.py`):** `build_evidence_id(query_id, chunk)` computes `ev_{sha256(query_id|document_id|v{version}|p{page}|chunk_id)[:16]}`, remaining deterministic across repeated runs and sensitive to `document_version` and `page_number`.

## 5. Tokenizer Selection & Chunking Algorithm (`intelligence/chunking/token_chunker.py`)

- **Tokenizer:** HuggingFace `tokenizers==0.23.3` loading `sentence-transformers/all-MiniLM-L6-v2` `tokenizer.json` **without** PyTorch or embedding weights (verified cached revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`).
- **Configuration (`ChunkingConfig`):** `target_tokens=180` (150–200 range), `overlap_tokens=25` (20–30 range), `max_model_tokens=256`.
- **Special Tokens & Token Count Verification:** Reserves 2 positions for `[CLS]` and `[SEP]` (`effective_max = 254`). Encodes with `add_special_tokens=False` so token offset tuples map directly to `normalized_text`, then independently encodes each emitted `chunk.text` to verify `token_count` and ensure `<= max_model_tokens` with special tokens included.
- **Algorithm:** Processes each page independently (never crosses page boundaries), steps by `max(1, min(target_tokens, effective_max) - overlap_tokens)` (preventing infinite loops), skips empty chunks, and handles arbitrarily long unbroken text.

## 6. Dependencies & Offline Operation

- **Phase 2 Manifests:** `intelligence/requirements-phase2.txt` and `intelligence/requirements-phase2.lock.txt` (`pymupdf==1.28.2`, `tokenizers==0.23.3`, `huggingface-hub==2.8.0`).
- **Initial Setup for Real MiniLM Tokenizer:** Download only `tokenizer.json` (~466 KB) once:
  ```powershell
  .\intelligence\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'tokenizer.json'))"
  ```
- **Offline Runtime:** `MiniLMTokenChunker` defaults to `local_files_only=True` (or accepts an explicit `tokenizer_path`), requiring zero internet access after `tokenizer.json` is cached.

## 7. Known Limitations

- Scanned/image-only PDFs produce `is_empty_text=True` and 0 chunks (OCR is deferred).
- Complex multi-column layouts or tables rely on PyMuPDF's default text reading order.
- Embeddings, FAISS/pgvector indexing, BM25, and Ollama inference are not implemented in this package.
