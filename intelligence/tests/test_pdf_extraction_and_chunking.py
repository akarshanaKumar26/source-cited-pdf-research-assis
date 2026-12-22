"""Comprehensive tests for Phase 2 PyMuPDF extraction, normalization, and MiniLM chunking."""

import json
from pathlib import Path

import pymupdf
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

from intelligence.chunking.token_chunker import MiniLMTokenChunker
from intelligence.citations.evidence_ids import build_evidence_id, build_evidence_reference
from intelligence.config.settings import ChunkingConfig
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.errors import ExtractionError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer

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


def _build_offline_bert_tokenizer() -> Tokenizer:
    """Create an in-memory WordPiece tokenizer for offline/clean-worktree tests."""
    vocab = {
        "[UNK]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "hello": 3,
        "world": 4,
        "pdf": 5,
        "research": 6,
        "evidence": 7,
        "page": 8,
        "one": 9,
        "two": 10,
        "token": 11,
        "chunk": 12,
        "cafe": 13,
        "a": 14,
        "##a": 15,
    }
    tok = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tok.pre_tokenizer = BertPreTokenizer()
    return tok


def _create_text_pdf(path: Path, pages_text: list[str], *, password: str | None = None) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 540, 780), text)
    if password:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        doc.save(str(path))
    doc.close()


def _create_image_only_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(50, 50, 100, 100), pixmap=pix)
    doc.save(str(path))
    doc.close()


def test_single_and_multipage_extraction_with_empty_and_unicode(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multi.pdf"
    _create_text_pdf(
        pdf_path,
        [
            "Hello   world\r\n\r\n\r\nResearch\u00a0page one",
            "",
            "Cafe\u0301 evidence page two",
        ],
    )

    extractor = PyMuPDFExtractor()
    normalizer = DeterministicTextNormalizer()
    raw_pages = extractor.extract_pages(pdf_path, "doc_multi", 1)
    assert len(raw_pages) == 3
    assert [p.page_number for p in raw_pages] == [1, 2, 3]
    assert raw_pages[1].is_empty_text is True
    assert raw_pages[1].suspected_scanned is False

    norm_pages = [normalizer.normalize_page(p) for p in raw_pages]
    assert "Hello world" in norm_pages[0].normalized_text
    assert "Research page one" in norm_pages[0].normalized_text
    assert norm_pages[1].normalized_text == ""
    assert "Café" in norm_pages[2].normalized_text or "Cafe" in norm_pages[2].normalized_text
    assert (
        normalizer.normalize_page(raw_pages[0].model_copy(update={"raw_text": "Hello   world\r\n\r\n\r\nResearch\u00a0page one"})).normalized_text
        == "Hello world\n\nResearch page one"
    )

    page_validator = _schema_validator("page_extraction.v1.schema.json")
    for p in norm_pages:
        page_validator.validate(p.to_contract_dict())


def test_extractor_handles_missing_corrupted_encrypted_and_no_text_pdfs(tmp_path: Path) -> None:
    extractor = PyMuPDFExtractor()

    with pytest.raises(ExtractionError, match="does not exist"):
        extractor.extract_pages(tmp_path / "missing.pdf", "d1", 1)

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a real pdf payload")
    with pytest.raises(ExtractionError, match="Malformed"):
        extractor.extract_pages(corrupt, "d2", 1)

    encrypted = tmp_path / "locked.pdf"
    _create_text_pdf(encrypted, ["Secret text"], password="secret")
    with pytest.raises(ExtractionError, match="Encrypted"):
        extractor.extract_pages(encrypted, "d3", 1)

    scanned = tmp_path / "scanned.pdf"
    _create_image_only_pdf(scanned)
    pages = extractor.extract_pages(scanned, "d4", 1)
    assert len(pages) == 1
    assert pages[0].is_empty_text is True
    assert pages[0].suspected_scanned is True

    chunker = MiniLMTokenChunker(tokenizer=_build_offline_bert_tokenizer())
    assert chunker.chunk_pages(pages, ChunkingConfig()) == []


def test_token_chunking_constraints_overlap_offsets_and_determinism(tmp_path: Path) -> None:
    # 250 words on page 1 + 20 words on page 2 + unbroken 40-char token
    p1_text = " ".join(["research evidence"] * 120) + " " + ("a" * 40)
    p2_text = " ".join(["token chunk"] * 10)
    pdf_path = tmp_path / "chunk_test.pdf"
    _create_text_pdf(pdf_path, [p1_text, p2_text])

    config = ChunkingConfig(target_tokens=180, overlap_tokens=25, max_model_tokens=256)
    orch = IntelligenceOrchestrator(
        extractor=PyMuPDFExtractor(),
        normalizer=DeterministicTextNormalizer(),
        chunker=MiniLMTokenChunker(tokenizer=_build_offline_bert_tokenizer()),
    )
    orch.config.chunking = config

    pages_1, chunks_1 = orch.extract_and_chunk_document(pdf_path, "doc_chk", 1)
    pages_2, chunks_2 = orch.extract_and_chunk_document(pdf_path, "doc_chk", 1)

    assert len(chunks_1) >= 3
    assert pages_1 == pages_2
    assert chunks_1 == chunks_2

    chunk_validator = _schema_validator("text_chunk.v1.schema.json")
    pages_by_num = {p.page_number: p for p in pages_1}

    for chunk in chunks_1:
        chunk_validator.validate(chunk.to_contract_dict())
        assert 1 <= chunk.token_count <= 180
        assert chunk.token_count <= config.max_model_tokens - 2
        page_norm = pages_by_num[chunk.page_number].normalized_text
        assert page_norm[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text.strip() != ""

    # Verify page boundaries are never crossed and overlap exists on multi-chunk page 1
    p1_chunks = [c for c in chunks_1 if c.page_number == 1]
    assert len(p1_chunks) >= 2
    assert p1_chunks[1].char_start < p1_chunks[0].char_end

    # Verify deterministic evidence IDs and document_version sensitivity
    ev_v1_a = build_evidence_id("qry_1", chunks_1[0])
    ev_v1_b = build_evidence_id("qry_1", chunks_2[0])
    assert ev_v1_a == ev_v1_b

    _, chunks_v2 = orch.extract_and_chunk_document(pdf_path, "doc_chk", 2)
    assert chunks_v2[0].chunk_id != chunks_1[0].chunk_id
    ev_v2 = build_evidence_reference("qry_1", chunks_v2[0])
    assert ev_v2.evidence_id != ev_v1_a
    assert ev_v2.document_version == 2
    _schema_validator("common.v1.schema.json")
