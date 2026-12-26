"""P6-I1-F validation tests: Unicode preservation, real MiniLM tokenizer, and offline orchestration."""

import json
import socket
from pathlib import Path

import pymupdf
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from intelligence.chunking.token_chunker import MiniLMTokenChunker, load_minilm_tokenizer
from intelligence.citations.evidence_ids import build_evidence_id, build_evidence_reference
from intelligence.config.settings import ChunkingConfig
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.contracts import PageExtraction
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer, normalize_text

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _schema_validator(schema_filename: str) -> Draft202012Validator:
    resources = []
    target = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == schema_filename:
            target = data
    assert target is not None
    return Draft202012Validator(target, registry=Registry().with_resources(resources))


def test_unicode_normalization_preserves_joiners_indic_emoji_and_idempotence() -> None:
    samples = [
        "Persian/Indic ZWNJ: \u0915\u094d\u200c\u0937 and ZWJ: \u0d15\u0d4d\u200d\u0d31",
        "ZWJ Emoji family: \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
        "Combining NFC: Cafe\u0301 vs \u00e9",
        "ZWSP\u200b and BOM\ufeff preserved   with\tspaces\r\n\r\n\r\nnext",
    ]
    for sample in samples:
        norm = normalize_text(sample)
        # Idempotence
        assert normalize_text(norm) == norm

    assert "\u200c" in normalize_text(samples[0])
    assert "\u200d" in normalize_text(samples[0])
    assert "\u200d" in normalize_text(samples[1])
    assert "Café" in normalize_text(samples[2])
    assert "\u200b" in normalize_text(samples[3])
    assert "\ufeff" in normalize_text(samples[3])
    assert normalize_text(samples[3]).endswith("spaces\n\nnext")


def test_actual_minilm_tokenizer_regression_and_token_limits() -> None:
    tok = load_minilm_tokenizer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    chunker = MiniLMTokenChunker(tokenizer=tok)
    config = ChunkingConfig(target_tokens=180, overlap_tokens=25, max_model_tokens=256)

    long_para = " ".join(
        [
            "Evidence-verified retrieval-augmented generation reduces unsupported claims while preserving useful answer coverage across complex technical PDFs."
        ]
        * 35
    )
    pages = [
        PageExtraction(
            document_id="doc_minilm",
            document_version=1,
            page_number=1,
            raw_text="Short text.",
            normalized_text="Short text.",
            extractor_name="pymupdf",
            extractor_version="1.28.2",
            is_empty_text=False,
            suspected_scanned=False,
        ),
        PageExtraction(
            document_id="doc_minilm",
            document_version=1,
            page_number=2,
            raw_text="",
            normalized_text="   \n  ",
            extractor_name="pymupdf",
            extractor_version="1.28.2",
            is_empty_text=True,
            suspected_scanned=False,
        ),
        PageExtraction(
            document_id="doc_minilm",
            document_version=1,
            page_number=3,
            raw_text=long_para,
            normalized_text=long_para,
            extractor_name="pymupdf",
            extractor_version="1.28.2",
            is_empty_text=False,
            suspected_scanned=False,
        ),
        PageExtraction(
            document_id="doc_minilm",
            document_version=1,
            page_number=4,
            raw_text="Punctuation-heavy: [1] (a/b); @x=3.14! Unicode: \u0928\u092e\u0938\u094d\u0924\u0947 \U0001f468\u200d\U0001f469\u200d\U0001f467.",
            normalized_text="Punctuation-heavy: [1] (a/b); @x=3.14! Unicode: \u0928\u092e\u0938\u094d\u0924\u0947 \U0001f468\u200d\U0001f469\u200d\U0001f467.",
            extractor_name="pymupdf",
            extractor_version="1.28.2",
            is_empty_text=False,
            suspected_scanned=False,
        ),
    ]

    chunks_a = chunker.chunk_pages(pages, config)
    chunks_b = chunker.chunk_pages(pages, config)
    assert chunks_a == chunks_b

    pages_by_num = {p.page_number: p for p in pages}
    p3_chunks = [c for c in chunks_a if c.page_number == 3]
    assert len(p3_chunks) >= 3
    assert [c.page_number for c in chunks_a if c.page_number == 2] == []
    # Overlap on page 3 and smaller final partial window
    assert p3_chunks[1].char_start < p3_chunks[0].char_end
    assert p3_chunks[-1].token_count <= 180

    for chunk in chunks_a:
        # Strict offset match
        assert pages_by_num[chunk.page_number].normalized_text[chunk.char_start : chunk.char_end] == chunk.text
        # Independent tokenization check (without assuming slice == re-encode)
        reencoded_no_special = tok.encode(chunk.text, add_special_tokens=False).ids
        reencoded_with_special = tok.encode(chunk.text, add_special_tokens=True).ids
        assert chunk.token_count == len(reencoded_no_special)
        assert len(reencoded_with_special) <= config.max_model_tokens


def test_real_extraction_orchestration_offline_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _block_network(*args, **kwargs):
        raise AssertionError("Unexpected outbound network attempt during offline extraction/chunking")

    monkeypatch.setattr(socket, "create_connection", _block_network)

    pdf_path = tmp_path / "offline_e2e.pdf"
    doc = pymupdf.open()
    for text in [
        "Page one: " + ("source-cited verification " * 20),
        "Page two: " + ("controlled abstention " * 20),
    ]:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 780), text)
    doc.save(str(pdf_path))
    doc.close()

    orch = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(local_files_only=True),
    )
    pages, chunks = orch.extract_and_chunk_document(pdf_path, "doc_e2e", 1)
    assert len(pages) == 2
    assert len(chunks) >= 2

    page_val = _schema_validator("page_extraction.v1.schema.json")
    chunk_val = _schema_validator("text_chunk.v1.schema.json")
    pages_by_num = {p.page_number: p for p in pages}

    for p in pages:
        page_val.validate(p.to_contract_dict())
    for c in chunks:
        chunk_val.validate(c.to_contract_dict())
        assert pages_by_num[c.page_number].normalized_text[c.char_start : c.char_end] == c.text

    # Evidence ID is query-scoped while chunk_id is query-independent
    ev_q1 = build_evidence_reference("qry_1", chunks[0])
    ev_q2 = build_evidence_id("qry_2", chunks[0])
    assert ev_q1.evidence_id != ev_q2
    assert ev_q1.original_text == chunks[0].text
    assert ev_q1.chunk_id == chunks[0].chunk_id


def test_tokenizer_loader_pins_revision_and_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intelligence.chunking import token_chunker
    from intelligence.pipeline.errors import ProviderUnavailableError

    bad_tok = tmp_path / "tokenizer.json"
    bad_tok.write_bytes(b'{"corrupted": true}')
    seen_calls: list[dict[str, object]] = []

    def _fake_download(**kwargs):
        seen_calls.append(kwargs)
        return str(bad_tok)

    monkeypatch.setattr(token_chunker, "hf_hub_download", _fake_download)

    with pytest.raises(ProviderUnavailableError, match="SHA-256 mismatch"):
        token_chunker.load_minilm_tokenizer(
            token_chunker.DEFAULT_TOKENIZER_REPO_ID,
            local_files_only=True,
        )

    assert len(seen_calls) == 1
    assert seen_calls[0]["revision"] == token_chunker.PINNED_TOKENIZER_REVISION
    assert seen_calls[0]["local_files_only"] is True
