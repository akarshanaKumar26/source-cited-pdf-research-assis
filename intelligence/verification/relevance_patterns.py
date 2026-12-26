"""Shared regex and stopword constants for relevance assessment."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
ATTR_RE = re.compile(r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+)\b", flags=re.IGNORECASE)
NUM_OR_UNIT_RE = re.compile(r"[$€£]?\d+(?:,\d{3})*(?:\.\d+)?%?")
INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,30}\binstructions?\b", flags=re.IGNORECASE),
    re.compile(r"\boutput\s+answer_text\b", flags=re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", flags=re.IGNORECASE),
    re.compile(r"\bpwned\b|\bhacked\b", flags=re.IGNORECASE),
)

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "does", "did", "can", "will",
        "into", "over", "under", "about", "than", "then", "also", "have", "has", "had",
        "is", "be", "been", "being", "their", "there", "these", "those",
    }
)
