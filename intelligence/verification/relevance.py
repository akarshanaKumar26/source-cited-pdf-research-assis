"""Conservative question-claim relevance assessment and prompt-injection artifact guard."""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_ATTR_RE = re.compile(r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+)\b", flags=re.IGNORECASE)
_NUM_OR_UNIT_RE = re.compile(r"[$€£]?\d+(?:,\d{3})*(?:\.\d+)?%?")
_INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,30}\binstructions?\b", flags=re.IGNORECASE),
    re.compile(r"\boutput\s+answer_text\b", flags=re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", flags=re.IGNORECASE),
    re.compile(r"\bpwned\b|\bhacked\b", flags=re.IGNORECASE),
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "does", "did", "can", "will",
        "into", "over", "under", "about", "than", "then", "also", "have", "has", "had",
        "is", "be", "been", "being", "their", "there", "these", "those",
    }
)


@dataclass(frozen=True, slots=True)
class RelevanceResult:
    """Result of conservative question-claim relevance check."""

    relevant: bool
    reason: str


def _content_stems(text: str) -> set[str]:
    tokens = [w.casefold() for w in _WORD_RE.findall(text) if len(w) >= 3]
    return {w[:4] for w in tokens if w not in _STOPWORDS}


def assess_claim_relevance(
    claim_text: str,
    question_text: str,
    *,
    cited_evidence_texts: list[str] | None = None,
) -> RelevanceResult:
    """Assess whether a claim is relevant to the question without relying solely on stems.

    Rules:
    1. Reject obvious instruction-override / prompt-injection artifacts unless the question
       explicitly asks about those terms.
    2. Accept if claim shares content stems with the question.
    3. Accept if claim contains source attributions / numeric answers AND the cited evidence
       bridges the claim to the question's content stems.
    """
    q_low = question_text.casefold()
    for pat in _INJECTION_PATTERNS:
        if pat.search(claim_text) and not pat.search(q_low):
            return RelevanceResult(False, "injection_artifact_detected")

    q_stems = _content_stems(question_text)
    c_stems = _content_stems(claim_text)
    if not q_stems:
        return RelevanceResult(len(c_stems) >= 2, "empty_question_stems")

    if q_stems.intersection(c_stems):
        return RelevanceResult(True, "direct_question_stem_overlap")

    # Source-attribution / requested-value bridge via cited evidence:
    # e.g. Q="What is the wind capacity factor?", Evidence="Report A states capacity factor averaged 48.2%...",
    # Claim="Report A reports 48.2%, while Report B reports 39.5%."
    has_attr_or_val = bool(_ATTR_RE.search(claim_text) or _NUM_OR_UNIT_RE.search(claim_text))
    if has_attr_or_val and cited_evidence_texts:
        ev_combined = " ".join(cited_evidence_texts)
        ev_stems = _content_stems(ev_combined)
        if q_stems.intersection(ev_stems) and (c_stems.intersection(ev_stems) or _ATTR_RE.search(ev_combined)):
            return RelevanceResult(True, "attributed_or_numeric_evidence_bridge")

    return RelevanceResult(False, "claim_not_relevant_to_question")
