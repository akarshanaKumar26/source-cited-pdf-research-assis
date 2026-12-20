"""Deterministic, non-destructive text normalization for extracted PDF pages."""

import re
import unicodedata

from intelligence.pipeline.contracts import PageExtraction

_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(raw_text: str) -> str:
    """Normalize extracted PDF text deterministically without altering meaning.

    Rules:
    1. Apply Unicode NFC normalization.
    2. Normalize CRLF and CR line endings to LF.
    3. Replace non-breaking spaces (U+00A0) with ASCII spaces.
    4. Preserve Unicode joiners/non-joiners (U+200C, U+200D), U+200B, U+FEFF,
       combining characters, multilingual text, punctuation, and symbols.
    5. Collapse consecutive horizontal whitespace per line and trim line-end spaces.
    6. Collapse 3+ consecutive newlines to 2 newlines and strip leading/trailing whitespace.
    """
    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


class DeterministicTextNormalizer:
    """Implements TextNormalizer using deterministic, meaning-preserving rules."""

    def normalize_page(self, page: PageExtraction) -> PageExtraction:
        """Populate normalized_text, is_empty_text, and char_count from raw_text."""
        normalized = normalize_text(page.raw_text)
        return page.model_copy(
            update={
                "normalized_text": normalized,
                "is_empty_text": len(normalized) == 0,
                "char_count": len(normalized),
            }
        )
