"""Deterministic evidence passage-window selection for NLI verification (P7-R5-D)."""

from __future__ import annotations

import re

_LINE_WRAP_RE = re.compile(r"(?<!\n)\n(?!\n)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "in", "on", "to", "for", "by", "with",
        "is", "are", "was", "were", "be", "been", "that", "this", "as", "at", "from",
    }
)


def normalize_pdf_line_wraps(text: str) -> str:
    """Collapse single PDF line-wrap newlines while preserving paragraph breaks."""
    unwrapped = _LINE_WRAP_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", unwrapped).strip()


def select_evidence_window(
    evidence_text: str,
    claim_text: str,
    *,
    max_chars: int = 900,
) -> str:
    """Select a deterministic, bounded passage window around claim-relevant sentences.

    - Preserves numbers, units, negation, and surrounding neighbor sentences.
    - Never alters EvidenceReference.original_text.
    - Caps output at max_chars so DeBERTa NLI stays safely below 512 tokens.
    """
    norm = normalize_pdf_line_wraps(evidence_text)
    if len(norm) <= max_chars and len(norm) <= 450:
        return norm

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(norm) if s.strip()]
    if len(sentences) <= 2:
        return norm[:max_chars]

    claim_tokens = {
        t.casefold()
        for t in _TOKEN_RE.findall(claim_text)
        if t.casefold() not in _STOPWORDS and len(t) > 1
    }
    if not claim_tokens:
        return norm[:max_chars]

    scores: list[tuple[int, int]] = []
    for idx, sent in enumerate(sentences):
        s_tokens = {t.casefold() for t in _TOKEN_RE.findall(sent)}
        overlap = len(claim_tokens & s_tokens)
        scores.append((overlap, -idx))

    best_idx = max(range(len(sentences)), key=lambda i: scores[i])
    start = max(0, best_idx - 1)
    end = min(len(sentences), best_idx + 2)
    window = " ".join(sentences[start:end])

    # If the 3-sentence window is still short and fits within max_chars, expand symmetrically
    while len(window) < max_chars and (start > 0 or end < len(sentences)):
        expanded = False
        if end < len(sentences):
            cand = " ".join(sentences[start : end + 1])
            if len(cand) <= max_chars:
                end += 1
                window = cand
                expanded = True
        if start > 0:
            cand = " ".join(sentences[start - 1 : end])
            if len(cand) <= max_chars:
                start -= 1
                window = cand
                expanded = True
        if not expanded:
            break

    return window[:max_chars]
