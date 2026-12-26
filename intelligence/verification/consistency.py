"""Deterministic numerical, unit, negation, identifier, and attribution consistency checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from intelligence.verification.relevance import assess_claim_relevance

_TECH_ID_RE = re.compile(r"\b[A-Z]{2,}(?:-\d+[A-Z0-9-]*|\d{3,}[A-Z0-9]*)\b")
_ATTRIBUTION_RE = re.compile(r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+)\b", flags=re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([$€£]?)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(%|°?[CFK]\b|wh/kg\b|mw\b|gw\b|kg\b|mg\b|g\b|ms\b|s\b|seconds?\b|years?\b|mhz\b|ghz\b)?",
    flags=re.IGNORECASE,
)

_NEGATION_WORDS = frozenset({"not", "never", "no", "none", "neither", "cannot", "without"})
_LOW_DIR = frozenset({"below", "under", "less", "lower", "fewer", "maximum", "max"})
_HIGH_DIR = frozenset({"above", "over", "more", "greater", "higher", "exceeds", "exceed", "minimum", "min"})
_WORD_RE = re.compile(r"[A-Za-z]+")

_UNIT_DOMAIN: dict[str, str] = {
    "%": "percent",
    "$": "currency",
    "€": "currency",
    "£": "currency",
    "c": "temp",
    "°c": "temp",
    "f": "temp",
    "°f": "temp",
    "k": "temp",
    "°k": "temp",
    "wh/kg": "energy_density",
    "mw": "power",
    "gw": "power",
    "kg": "mass",
    "mg": "mass",
    "g": "mass",
    "ms": "time",
    "s": "time",
    "second": "time",
    "seconds": "time",
    "year": "duration",
    "years": "duration",
    "mhz": "freq",
    "ghz": "freq",
}


@dataclass(frozen=True, slots=True)
class ParsedQuantity:
    value: float
    unit: str
    domain: str


@dataclass(frozen=True, slots=True)
class ConsistencyCheckResult:
    """Outcome of deterministic high-risk factual consistency checks."""

    passed: bool
    contradiction_detected: bool
    reasons: tuple[str, ...] = ()


def _strip_tech_ids(text: str) -> str:
    return _TECH_ID_RE.sub(" ", text)


def extract_quantities(text: str) -> list[ParsedQuantity]:
    """Extract normalized quantities (thousands separators, decimals, currency, units, sci notation)."""
    cleaned = _strip_tech_ids(text)
    out: list[ParsedQuantity] = []
    for curr, num_str, unit in _NUM_TOKEN_RE.findall(cleaned):
        if not num_str:
            continue
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        norm_unit = (unit or curr or "").strip().casefold()
        if norm_unit in {"second", "seconds"}:
            norm_unit = "s"
        elif norm_unit in {"year", "years"}:
            norm_unit = "years"
        domain = _UNIT_DOMAIN.get(norm_unit, "plain")
        out.append(ParsedQuantity(value=val, unit=norm_unit, domain=domain))
    return out


def check_claim_consistency(
    claim_text: str,
    evidence_texts: list[str],
) -> ConsistencyCheckResult:
    """Detect deterministic numerical, unit, identifier, polarity, or attribution mismatches.

    Distinguishes absent numerical values (insufficient) from conflicting values
    within the same domain/entity (contradicted).
    """
    combined_ev = "\n".join(evidence_texts)
    reasons: list[str] = []
    contradiction = False

    # 1. Technical identifiers (e.g. INV-7742B, XR-409B, CVE-2024-8812, UN3480)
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

    # 3. Quantities: distinguish matched vs domain-conflict (contradiction) vs absent (insufficient)
    claim_qs = extract_quantities(claim_text)
    if claim_qs:
        ev_qs = extract_quantities(combined_ev)
        for cq in claim_qs:
            matched = any(
                abs(cq.value - eq.value) <= 1e-4
                and (cq.unit == eq.unit or not cq.unit or not eq.unit)
                for eq in ev_qs
            )
            if matched:
                continue

            same_domain_ev = [
                eq
                for eq in ev_qs
                if eq.domain == cq.domain or (cq.domain == "plain" and eq.domain == "plain")
            ]
            if same_domain_ev:
                contradiction = True
                reasons.append(f"numeric_mismatch:{cq.value}{cq.unit}")
            else:
                reasons.append(f"numeric_absent:{cq.value}{cq.unit}")

    # 4. Comparative / directional polarity (below vs above)
    claim_words = {w.casefold() for w in _WORD_RE.findall(claim_text)}
    ev_words = {w.casefold() for w in _WORD_RE.findall(combined_ev)}
    if (claim_words & _LOW_DIR and ev_words & _HIGH_DIR and not (ev_words & _LOW_DIR)) or (
        claim_words & _HIGH_DIR and ev_words & _LOW_DIR and not (ev_words & _HIGH_DIR)
    ):
        contradiction = True
        reasons.append("directional_polarity_mismatch")

    # 5. Negation polarity check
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


def is_claim_relevant_to_question(
    claim_text: str,
    question_text: str,
    *,
    cited_evidence_texts: list[str] | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around assess_claim_relevance()."""
    return assess_claim_relevance(
        claim_text,
        question_text,
        cited_evidence_texts=cited_evidence_texts,
    ).relevant
