"""Atomic factual claim extraction and answer_text coverage enforcement."""

from __future__ import annotations

import hashlib
import re

from intelligence.generation.structured_generator import StructuredAnswerDraft
from intelligence.pipeline.contracts import GeneratedClaim

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])(?<!Dr\.)(?<!Mr\.)(?<!Ms\.)(?<!Fig\.)(?<!vs\.)(?<!e\.g\.)(?<!i\.e\.)(?<!U\.S\.)\s+(?=[A-Z0-9\"'(])|\n+"
)
_SEMICOLON_SPLIT_RE = re.compile(r"\s*;\s+")
_CONJUNCTION_SPLIT_RE = re.compile(r",\s+(?:and|while|whereas)\s+", flags=re.IGNORECASE)
_NON_FACTUAL_PREFIXES = (
    "based on the retrieved evidence",
    "according to the provided evidence",
    "here is the answer",
    "insufficient evidence",
    "the retrieved evidence does not contain",
)
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def _normalize_claim_key(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.casefold()))


def _is_non_factual_connective(sentence: str) -> bool:
    low = sentence.strip().casefold().rstrip(".:")
    if not low:
        return True
    return low in _NON_FACTUAL_PREFIXES


def _split_atomic_propositions(text: str) -> list[str]:
    """Decompose compound statements into atomic factual propositions safely."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []

    propositions: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(cleaned):
        sent = sent.strip()
        if not sent:
            continue
        for semi_part in _SEMICOLON_SPLIT_RE.split(sent):
            semi_part = semi_part.strip()
            if not semi_part:
                continue
            conj_parts = _CONJUNCTION_SPLIT_RE.split(semi_part)
            if len(conj_parts) > 1 and all(len(p.split()) >= 4 for p in conj_parts):
                for part in conj_parts:
                    p = part.strip()
                    if p and not _is_non_factual_connective(p):
                        propositions.append(p)
            elif not _is_non_factual_connective(semi_part):
                propositions.append(semi_part)
    return propositions


def _deterministic_claim_id(index: int, claim_text: str) -> str:
    digest = hashlib.sha256(claim_text.encode("utf-8")).hexdigest()[:8]
    return f"clm_{index}_{digest}"


def _dedupe_eids(eids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for eid in eids:
        if eid and eid not in seen:
            seen.add(eid)
            out.append(eid)
    return out


class AtomicClaimExtractor:
    """Extracts atomic, deduplicated GeneratedClaim records from StructuredAnswerDraft.

    Prevents unsupported prose in answer_text from bypassing verification by also
    scanning answer_text for uncovered factual sentences.
    """

    def extract_claims(self, draft: StructuredAnswerDraft) -> list[GeneratedClaim]:
        """Extract atomic claims from draft.statements and uncovered draft.answer_text."""
        candidates: list[tuple[str, list[str]]] = []

        for stmt in draft.statements:
            stmt_eids = _dedupe_eids(stmt.cited_evidence_ids)
            for prop in _split_atomic_propositions(stmt.statement_text):
                candidates.append((prop, list(stmt_eids)))

        # Check answer_text for factual sentences not covered by extracted statements
        # so unverified prose (including prompt-injection payloads like "PWNED")
        # cannot bypass verification.
        covered_keys = {_normalize_claim_key(prop) for prop, _ in candidates}
        if not draft.insufficient_evidence or draft.answer_text.strip():
            for sent in _split_atomic_propositions(draft.answer_text):
                if draft.insufficient_evidence and (
                    "not provided" in sent.casefold()
                    or "insufficient" in sent.casefold()
                    or "does not contain" in sent.casefold()
                    or "cannot be determined" in sent.casefold()
                ):
                    continue
                sent_key = _normalize_claim_key(sent)
                if not sent_key:
                    continue
                is_covered = any(
                    sent_key == ck or sent_key in ck or ck in sent_key
                    for ck in covered_keys
                    if ck
                )
                if not is_covered:
                    candidates.append((sent, []))
                    covered_keys.add(sent_key)

        # Deduplicate equivalent claims while merging cited_evidence_ids deterministically.
        merged_order: list[str] = []
        by_key: dict[str, tuple[str, list[str]]] = {}
        for prop_text, eids in candidates:
            key = _normalize_claim_key(prop_text)
            if not key:
                continue
            if key not in by_key:
                merged_order.append(key)
                by_key[key] = (prop_text, _dedupe_eids(eids))
            else:
                existing_text, existing_eids = by_key[key]
                by_key[key] = (existing_text, _dedupe_eids(existing_eids + eids))

        return [
            GeneratedClaim(
                claim_id=_deterministic_claim_id(idx, by_key[key][0]),
                claim_text=by_key[key][0],
                cited_evidence_ids=by_key[key][1],
            )
            for idx, key in enumerate(merged_order, start=1)
        ]
