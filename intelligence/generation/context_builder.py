"""Deterministic, budget-aware evidence context builder for LLM RAG prompting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from xml.sax.saxutils import escape

from intelligence.pipeline.contracts import EvidenceReference, RetrievedEvidence
from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope

_SYSTEM_OVERHEAD_TOKENS = 280
_PER_ITEM_OVERHEAD_TOKENS = 48


def estimate_qwen_tokens(text: str) -> int:
    """Conservative token budget heuristic for Qwen3 context packing.

    Accounts for multilingual (non-ASCII) and punctuation-heavy text where BPE
    tokenizers can emit ~1 token per character, rather than assuming a fixed
    3-chars-per-token ratio or MiniLM WordPiece counts. This remains a
    conservative heuristic rather than an exact Qwen tokenizer bound.
    """
    if not text:
        return 0
    non_ascii_or_punct = sum(
        1 for ch in text if ord(ch) > 127 or (not ch.isalnum() and not ch.isspace())
    )
    ascii_alnum = sum(1 for ch in text if ord(ch) <= 127 and ch.isalnum())
    spaces = sum(1 for ch in text if ch.isspace())
    detailed = non_ascii_or_punct + math.ceil((ascii_alnum + spaces) / 2.5)
    return max(1, math.ceil(len(text) / 2.0), detailed)


def _sanitize_untrusted_text(text: str) -> str:
    """Escape XML-like delimiters inside untrusted PDF text so it cannot break data tags."""
    return escape(text)


@dataclass(frozen=True, slots=True)
class BuiltEvidenceContext:
    """Bounded, authorized evidence payload ready for structured prompting."""

    evidence_text_block: str
    included_evidence: tuple[RetrievedEvidence, ...]
    evidence_by_id: dict[str, EvidenceReference]
    skipped_evidence_ids: tuple[str, ...]
    estimated_tokens: int


class EvidenceContextBuilder:
    """Constructs bounded, authorized evidence context without truncating citation text."""

    def __init__(
        self,
        *,
        max_context_tokens: int = 2048,
        output_reserve_tokens: int = 512,
        system_reserve_tokens: int = _SYSTEM_OVERHEAD_TOKENS,
    ) -> None:
        if max_context_tokens < 512:
            raise ContractValidationError("max_context_tokens must be >= 512")
        if output_reserve_tokens < 64 or output_reserve_tokens >= max_context_tokens:
            raise ContractValidationError("output_reserve_tokens must be in [64, max_context_tokens)")
        if system_reserve_tokens < 0 or (output_reserve_tokens + system_reserve_tokens) >= max_context_tokens:
            raise ContractValidationError("Reserved tokens exceed max_context_tokens")
        self._max_context_tokens = max_context_tokens
        self._output_reserve_tokens = output_reserve_tokens
        self._system_reserve_tokens = system_reserve_tokens

    def build(
        self,
        *,
        question_text: str,
        retrieved_evidence: list[RetrievedEvidence],
        authorization_scope: RetrievalAuthorizationScope | None,
    ) -> BuiltEvidenceContext:
        """Validate authorization and pack retrieved evidence within the token budget."""
        if not isinstance(question_text, str) or not question_text.strip():
            raise ContractValidationError("question_text must be a non-empty string")
        if authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope when building LLM context."
            )

        question_tokens = estimate_qwen_tokens(question_text) + 32
        available_budget = (
            self._max_context_tokens
            - self._output_reserve_tokens
            - self._system_reserve_tokens
            - question_tokens
        )
        if available_budget <= 0:
            raise ContractValidationError("Question exceeds available LLM context budget")

        # Deterministic ordering by rank ascending, then evidence_id.
        ordered = sorted(
            retrieved_evidence,
            key=lambda item: (item.rank, item.evidence.evidence_id),
        )

        allowed_docs = authorization_scope.authorized_document_ids
        included: list[RetrievedEvidence] = []
        evidence_by_id: dict[str, EvidenceReference] = {}
        skipped_ids: list[str] = []
        blocks: list[str] = []
        used_tokens = 0
        seen_eids: set[str] = set()

        for item in ordered:
            ev = item.evidence
            if not authorization_scope.is_chunk_authorized(
                workspace_id=authorization_scope.workspace_id,
                document_id=ev.document_id,
                document_version=ev.document_version,
                allowed_doc_ids=allowed_docs,
            ):
                raise InvalidEvidenceReferenceError(
                    f"Unauthorized evidence item rejected from LLM context: "
                    f"doc={ev.document_id} v={ev.document_version}"
                )

            if ev.evidence_id in seen_eids:
                continue
            seen_eids.add(ev.evidence_id)

            safe_text = _sanitize_untrusted_text(ev.original_text)
            formatted = (
                f'<evidence_item evidence_id="{escape(ev.evidence_id)}" '
                f'document_id="{escape(ev.document_id)}" '
                f'document_version="{ev.document_version}" '
                f'page_number="{ev.page_number}" '
                f'chunk_id="{escape(ev.chunk_id)}">\n'
                f"{safe_text}\n"
                f"</evidence_item>"
            )
            item_tokens = estimate_qwen_tokens(formatted) + _PER_ITEM_OVERHEAD_TOKENS
            if used_tokens + item_tokens > available_budget:
                # Never silently truncate evidence text; omit oversized/excess items cleanly.
                skipped_ids.append(ev.evidence_id)
                continue

            blocks.append(formatted)
            included.append(item)
            evidence_by_id[ev.evidence_id] = ev
            used_tokens += item_tokens

        return BuiltEvidenceContext(
            evidence_text_block="\n".join(blocks),
            included_evidence=tuple(included),
            evidence_by_id=evidence_by_id,
            skipped_evidence_ids=tuple(skipped_ids),
            estimated_tokens=used_tokens,
        )
