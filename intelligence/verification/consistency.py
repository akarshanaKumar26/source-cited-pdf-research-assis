"""Deterministic dimension-aware numerical, unit, negation, identifier, and attribution consistency checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from intelligence.verification.relevance import assess_claim_relevance

_TECH_ID_RE = re.compile(r"\b[A-Z]{2,}(?:-\d+[A-Z0-9-]*|\d{3,}[A-Z0-9]*)\b")
_DOC_REF_RE = re.compile(
    r"\b(?:(?:NIST\s+)?FIPS(?:\s+Publication)?\s+\d+|Publication\s+\d+|(?:page|pages|p\.)\s*\d+)\b",
    flags=re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+)\b", flags=re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([$€£]|USD|EUR|GBP)?"
    r"\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"\s*(%|°?[CFK]\b|Wh/kg\b|wh/kg\b|MPa\b|kPa\b|Pa\b|bar\b|mm\b|cm\b|km\b|m\b|mg\b|kg\b|g\b|mW\b|kW\b|MW\b|W\b|kWh\b|Wh\b|kJ\b|J\b|ms\b|s\b|seconds?\b|minutes?\b|min\b|hours?\b|hr\b|days?\b|MHz\b|GHz\b|[A-Za-z]{2,12}\b)?"
)

_NEGATION_WORDS = frozenset({"not", "never", "no", "none", "neither", "cannot", "without"})
_LOW_DIR = frozenset({"below", "under", "less", "lower", "fewer", "maximum", "max"})
_HIGH_DIR = frozenset({"above", "over", "more", "greater", "higher", "exceeds", "exceed", "minimum", "min"})
_WORD_RE = re.compile(r"[A-Za-z]+")

# Case-sensitive conversion table: unit -> (dimension, multiplicative_factor_to_base)
_UNIT_SPECS: dict[str, tuple[str, float]] = {
    "%": ("percent", 1.0),
    "$": ("currency_usd", 1.0),
    "USD": ("currency_usd", 1.0),
    "€": ("currency_eur", 1.0),
    "EUR": ("currency_eur", 1.0),
    "£": ("currency_gbp", 1.0),
    "GBP": ("currency_gbp", 1.0),
    # Pressure (base: Pa)
    "Pa": ("pressure", 1.0),
    "kPa": ("pressure", 1_000.0),
    "MPa": ("pressure", 1_000_000.0),
    "bar": ("pressure", 100_000.0),
    # Length (base: m)
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "m": ("length", 1.0),
    "km": ("length", 1_000.0),
    # Mass (base: g)
    "mg": ("mass", 0.001),
    "g": ("mass", 1.0),
    "kg": ("mass", 1_000.0),
    # Power (base: W) - preserves mW vs MW case distinction
    "mW": ("power", 0.001),
    "W": ("power", 1.0),
    "kW": ("power", 1_000.0),
    "MW": ("power", 1_000_000.0),
    # Energy (base: J)
    "J": ("energy", 1.0),
    "kJ": ("energy", 1_000.0),
    "Wh": ("energy", 3_600.0),
    "kWh": ("energy", 3_600_000.0),
    # Time (base: s)
    "ms": ("time", 0.001),
    "s": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "min": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "hr": ("time", 3_600.0),
    "hour": ("time", 3_600.0),
    "hours": ("time", 3_600.0),
    "day": ("time", 86_400.0),
    "days": ("time", 86_400.0),
    # Duration (years kept separate from exact seconds due to leap-year ambiguity)
    "year": ("duration_years", 1.0),
    "years": ("duration_years", 1.0),
    # Specific energy, voltage & frequency
    "Wh/kg": ("energy_density", 1.0),
    "wh/kg": ("energy_density", 1.0),
    "V": ("voltage", 1.0),
    "volt": ("voltage", 1.0),
    "volts": ("voltage", 1.0),
    "MHz": ("frequency", 1_000_000.0),
    "GHz": ("frequency", 1_000_000_000.0),
}

_TEMP_CANON = {
    "C": "C",
    "°C": "C",
    "celsius": "C",
    "K": "K",
    "°K": "K",
    "kelvin": "K",
    "F": "F",
    "°F": "F",
    "fahrenheit": "F",
}

_NON_UNIT_TRAILING_WORDS = frozenset(
    {
        "in", "on", "at", "of", "to", "for", "by", "and", "or", "is", "are", "was", "were",
        "the", "a", "an", "with", "from", "under", "over", "below", "above", "between",
        "patients", "centers", "samples", "trials", "reports", "cells", "modules", "units",
        "power", "efficiency", "capacity", "factor", "manufacturer",
    }
)


@dataclass(frozen=True, slots=True)
class ParsedQuantity:
    value: float
    unit: str
    domain: str
    base_value: float


@dataclass(frozen=True, slots=True)
class ConsistencyCheckResult:
    """Outcome of deterministic high-risk factual consistency checks."""

    passed: bool
    contradiction_detected: bool
    reasons: tuple[str, ...] = ()


def _strip_tech_ids(text: str) -> str:
    return _DOC_REF_RE.sub(" ", _TECH_ID_RE.sub(" ", text))


def _to_base_quantity(val: float, raw_unit: str, curr_prefix: str = "") -> ParsedQuantity:
    unit = raw_unit.strip()
    if unit.casefold() in _NON_UNIT_TRAILING_WORDS:
        unit = ""
    if not unit and curr_prefix:
        unit = curr_prefix.strip()
    if not unit:
        return ParsedQuantity(value=val, unit="", domain="plain", base_value=val)

    temp_key = _TEMP_CANON.get(unit) or _TEMP_CANON.get(unit.casefold())
    if temp_key is not None:
        if temp_key == "C":
            base_c = val
        elif temp_key == "K":
            base_c = val - 273.15
        else:
            base_c = (val - 32.0) * (5.0 / 9.0)
        return ParsedQuantity(value=val, unit=temp_key, domain="temp", base_value=base_c)

    spec = _UNIT_SPECS.get(unit)
    if spec is None and unit.casefold() in {"second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "year", "years"}:
        spec = _UNIT_SPECS.get(unit.casefold())
    if spec is not None:
        domain, factor = spec
        return ParsedQuantity(value=val, unit=unit, domain=domain, base_value=val * factor)

    if unit.casefold() in _NON_UNIT_TRAILING_WORDS:
        return ParsedQuantity(value=val, unit="", domain="plain", base_value=val)

    # Unknown/ambiguous unit: keep isolated under its exact unit domain.
    return ParsedQuantity(value=val, unit=unit, domain=f"unknown:{unit}", base_value=val)


def extract_quantities(text: str) -> list[ParsedQuantity]:
    """Extract normalized quantities with case-sensitive unit and dimension awareness."""
    cleaned = _strip_tech_ids(text)
    out: list[ParsedQuantity] = []
    for curr, num_str, unit in _NUM_TOKEN_RE.findall(cleaned):
        if not num_str:
            continue
        try:
            val = float(num_str.replace(",", ""))
            if val == 0.0:
                val = 0.0
        except ValueError:
            continue
        raw_u = unit.strip()
        out.append(_to_base_quantity(val, raw_u, curr.strip() if curr else ""))
    return out


def _quantities_match(cq: ParsedQuantity, eq: ParsedQuantity) -> bool:
    if cq.domain != eq.domain:
        # Allow plain untyped number only if one side is untyped and values match
        if not cq.unit and eq.domain == "plain":
            return abs(cq.value - eq.value) <= 1e-4
        if cq.domain == "plain" and not eq.unit:
            return abs(cq.value - eq.value) <= 1e-4
        return False
    scale = max(1.0, abs(cq.base_value), abs(eq.base_value))
    return abs(cq.base_value - eq.base_value) <= (1e-4 * scale)


def build_nli_unit_equivalence_note(claim_text: str, evidence_text: str) -> str:
    """Annotate equivalent cross-unit quantities for NLI without altering original_text."""
    c_qs = extract_quantities(claim_text)
    e_qs = extract_quantities(evidence_text)
    notes: list[str] = []
    for cq in c_qs:
        if not cq.unit or cq.domain in {"plain", "percent"}:
            continue
        for eq in e_qs:
            if eq.domain == cq.domain and eq.unit and eq.unit != cq.unit and _quantities_match(cq, eq):
                notes.append(f"{eq.value:g} {eq.unit} = {cq.value:g} {cq.unit}")
                break
    if not notes:
        return ""
    return "\n[Equivalent quantities: " + "; ".join(notes) + "]"


def check_claim_consistency(
    claim_text: str,
    evidence_texts: list[str],
) -> ConsistencyCheckResult:
    """Detect deterministic numerical, unit, identifier, polarity, or attribution mismatches."""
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

    # 3. Dimension-aware quantities: matched vs domain conflict (contradiction) vs absent (insufficient)
    claim_qs = extract_quantities(claim_text)
    if claim_qs:
        ev_qs = extract_quantities(combined_ev)
        for cq in claim_qs:
            if any(_quantities_match(cq, eq) for eq in ev_qs):
                continue
            same_domain_ev = [eq for eq in ev_qs if eq.domain == cq.domain]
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
