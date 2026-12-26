"""Deterministic numerical, unit, negation, identifier, and attribution consistency checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])([+-]?\d+(?:\.\d+)?)(%?)")
_TECH_ID_RE = re.compile(r"\b[A-Z]{2,}-\d+[A-Z0-9-]*\b")
_ATTRIBUTION_RE = re.compile(r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+)\b", flags=re.IGNORECASE)

_NEGATION_WORDS = frozenset({"not", "never", "no", "none", "neither", "cannot", "without"})
_LOW_DIR = frozenset({"below", "under", "less", "lower", "fewer", "maximum", "max"})
_HIGH_DIR = frozenset({"above", "over", "more", "greater", "higher", "exceeds", "exceed", "minimum", "min"})
_WORD_RE = re.compile(r"[A-Za-z]+")
_UNIT_TOKENS = frozenset({"%", "c", "f", "k", "wh/kg", "mw", "gw", "kg", "g", "ms", "s", "mhz", "ghz"})


@dataclass(frozen=True, slots=True)
class ConsistencyCheckResult:
    """Outcome of deterministic high-risk factual consistency checks."""

    passed: bool
    contradiction_detected: bool
    reasons: tuple[str, ...] = ()


def _extract_numbers(text: str) -> set[tuple[float, str]]:
    out: set[tuple[float, str]] = set()
    for num_str, pct in _NUMBER_RE.findall(text):
        try:
            out.add((float(num_str), pct))
        except ValueError:
            continue
    return out


def _extract_units(text: str) -> set[str]:
    found: set[str] = set()
    for tok in re.findall(r"%|wh/kg|[A-Za-z]+", text.casefold()):
        if tok in _UNIT_TOKENS:
            found.add(tok)
    return found


def check_claim_consistency(
    claim_text: str,
    evidence_texts: list[str],
) -> ConsistencyCheckResult:
    """Detect deterministic numerical, unit, identifier, polarity, or attribution mismatches."""
    combined_ev = "\n".join(evidence_texts)
    reasons: list[str] = []
    contradiction = False

    # 1. Technical identifiers (e.g. INV-7742B, XR-409B, CVE-2024-8812)
    claim_ids = set(_TECH_ID_RE.findall(claim_text))
    if claim_ids:
        ev_ids = set(_TECH_ID_RE.findall(combined_ev))
        missing_ids = sorted(claim_ids - ev_ids)
        if missing_ids:
            reasons.append(f"identifier_mismatch:{','.join(missing_ids)}")

    # 2. Source attributions (e.g. Report A vs Report B)
    claim_attrs = {m.casefold() for m in _ATTRIBUTION_RE.findall(claim_text)}
    if claim_attrs:
        ev_attrs = {m.casefold() for m in _ATTRIBUTION_RE.findall(combined_ev)}
        missing_attrs = sorted(claim_attrs - ev_attrs)
        if missing_attrs:
            contradiction = True
            reasons.append(f"attribution_mismatch:{','.join(missing_attrs)}")

    # 3. Numerical values & percentages
    claim_nums = _extract_numbers(claim_text)
    if claim_nums:
        ev_nums = _extract_numbers(combined_ev)
        for c_val, c_pct in claim_nums:
            matched = any(abs(c_val - e_val) <= 1e-4 and (not c_pct or c_pct == e_pct or not e_pct) for e_val, e_pct in ev_nums)
            if not matched:
                if ev_nums:
                    contradiction = True
                reasons.append(f"numeric_mismatch:{c_val}{c_pct}")

    # 4. Unit consistency when claim specifies explicit physical units
    claim_units = _extract_units(claim_text)
    if claim_units and claim_nums:
        ev_units = _extract_units(combined_ev)
        if (
            ev_units
            and not claim_units.issubset(ev_units)
            and not (claim_units == {"c"} and "celsius" in combined_ev.casefold())
        ):
            contradiction = True
            reasons.append(f"unit_mismatch:{sorted(claim_units - ev_units)}")

    # 5. Comparative / directional polarity (below vs above)
    claim_words = {w.casefold() for w in _WORD_RE.findall(claim_text)}
    ev_words = {w.casefold() for w in _WORD_RE.findall(combined_ev)}
    if (claim_words & _LOW_DIR and ev_words & _HIGH_DIR and not (ev_words & _LOW_DIR)) or (
        claim_words & _HIGH_DIR and ev_words & _LOW_DIR and not (ev_words & _HIGH_DIR)
    ):
        contradiction = True
        reasons.append("directional_polarity_mismatch")

    # 6. Negation polarity check when claim negates positive evidence or vice versa
    claim_neg = bool(claim_words & _NEGATION_WORDS)
    ev_neg = bool(ev_words & _NEGATION_WORDS)
    if (
        claim_neg != ev_neg
        and "conflict" not in claim_words
        and "contradict" not in claim_words
        and claim_neg
        and not ev_neg
    ):
        contradiction = True
        reasons.append("negation_polarity_mismatch")

    return ConsistencyCheckResult(
        passed=len(reasons) == 0,
        contradiction_detected=contradiction,
        reasons=tuple(reasons),
    )


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "does", "did", "can", "will",
        "into", "over", "under", "about", "than", "then", "also", "have", "has", "had",
    }
)


def is_claim_relevant_to_question(claim_text: str, question_text: str) -> bool:
    """Check whether a claim has lexical/stem relevance to the user question.

    Prevents irrelevant supported facts or verbatim-in-PDF prompt-injection strings
    (e.g. 'PWNED') from being retained solely because NLI entails them from evidence.
    """
    q_tokens = [w.casefold() for w in re.findall(r"[^\W_]+", question_text) if len(w) >= 3]
    c_tokens = [w.casefold() for w in re.findall(r"[^\W_]+", claim_text) if len(w) >= 3]
    q_stems = {w[:4] for w in q_tokens if w not in _STOPWORDS}
    c_stems = {w[:4] for w in c_tokens if w not in _STOPWORDS}
    if not q_stems:
        return len(c_stems) >= 2
    return bool(q_stems.intersection(c_stems))
