"""Structured answer generator with JSON validation and bounded repair."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intelligence.config.settings import ModelProviderConfig
from intelligence.generation.context_builder import BuiltEvidenceContext, EvidenceContextBuilder
from intelligence.generation.prompts import build_rag_prompts
from intelligence.pipeline.contracts import GeneratedClaim, RetrievedEvidence
from intelligence.pipeline.errors import ContractValidationError
from intelligence.providers.interfaces import LLMProvider
from intelligence.providers.ollama_provider import OllamaLLMProvider, strip_thinking_traces
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope


class RawGeneratedStatement(BaseModel):
    """Atomic statement emitted by the LLM referencing supplied evidence IDs."""

    model_config = ConfigDict(extra="forbid")

    statement_text: str = Field(min_length=1)
    cited_evidence_ids: list[str] = Field(default_factory=list)


class StructuredAnswerDraft(BaseModel):
    """Validated structured JSON output returned by the local LLM."""

    model_config = ConfigDict(extra="forbid")

    answer_text: str = Field(min_length=1)
    insufficient_evidence: bool
    statements: list[RawGeneratedStatement] = Field(default_factory=list)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class OllamaAnswerGenerator:
    """Structured AnswerGenerator backed by a configurable LLMProvider (Ollama by default)."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        max_retries: int = 1,
    ) -> None:
        if max_retries < 0 or max_retries > 3:
            raise ContractValidationError("max_retries must be in [0, 3]")
        self._provider: LLMProvider = provider or OllamaLLMProvider()
        self._max_retries = max_retries

    def generate_claims(
        self,
        question_text: str,
        evidence: list[RetrievedEvidence],
        config: ModelProviderConfig,
        *,
        authorization_scope: RetrievalAuthorizationScope | None = None,
    ) -> tuple[str, list[GeneratedClaim]]:
        """AnswerGenerator protocol method returning (answer_text, list[GeneratedClaim])."""
        draft, claims = self.generate_draft(
            question_text=question_text,
            evidence=evidence,
            config=config,
            authorization_scope=authorization_scope,
        )
        return draft.answer_text, claims

    def generate_draft(
        self,
        question_text: str,
        evidence: list[RetrievedEvidence],
        config: ModelProviderConfig,
        *,
        authorization_scope: RetrievalAuthorizationScope | None = None,
        context_builder: EvidenceContextBuilder | None = None,
        system_prompt_override: str | None = None,
    ) -> tuple[StructuredAnswerDraft, list[GeneratedClaim]]:
        """Build bounded context, invoke LLM with JSON schema, validate, and return claims."""
        if not isinstance(question_text, str) or not question_text.strip():
            raise ContractValidationError("question_text must be a non-empty string")

        if authorization_scope is None:
            # Build a scope from the supplied evidence only if caller did not pass one?
            # No: fail closed unless explicit authorization_scope is provided!
            from intelligence.pipeline.errors import InvalidEvidenceReferenceError

            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope for answer generation."
            )

        builder = context_builder or EvidenceContextBuilder(
            max_context_tokens=config.num_ctx,
            output_reserve_tokens=config.num_predict,
        )
        built: BuiltEvidenceContext = builder.build(
            question_text=question_text,
            retrieved_evidence=evidence,
            authorization_scope=authorization_scope,
        )

        if not built.included_evidence:
            draft = StructuredAnswerDraft(
                answer_text="Insufficient authorized evidence to answer the question.",
                insufficient_evidence=True,
                statements=[],
            )
            return draft, []

        allowed_eids = set(built.evidence_by_id.keys())
        schema = StructuredAnswerDraft.model_json_schema()
        feedback: str | None = None
        last_error: str = "Unknown generation failure"

        for attempt in range(self._max_retries + 1):
            sys_prompt, user_prompt = build_rag_prompts(
                question_text=question_text,
                evidence_text_block=built.evidence_text_block,
                repair_feedback=feedback,
                system_prompt_override=system_prompt_override,
            )
            if isinstance(self._provider, OllamaLLMProvider):
                raw_text = self._provider.generate_structured(
                    sys_prompt,
                    user_prompt,
                    config,
                    format_schema=schema,
                )
            else:
                raw_text = self._provider.generate_structured(
                    sys_prompt,
                    user_prompt,
                    config,
                )

            try:
                draft = self._parse_and_validate(raw_text, allowed_eids)
                claims = [
                    GeneratedClaim(
                        claim_id=f"clm_{idx}",
                        claim_text=stmt.statement_text.strip(),
                        cited_evidence_ids=_dedupe_preserve_order(stmt.cited_evidence_ids),
                    )
                    for idx, stmt in enumerate(draft.statements, start=1)
                ]
                return draft, claims
            except ContractValidationError as exc:
                last_error = str(exc)
                if "truncated" in last_error.lower():
                    feedback = (
                        f"Your previous JSON was truncated ({last_error}). "
                        "Shorten answer_text (<= 80 words) and include at most 3 concise statements "
                        "so the JSON completes cleanly. "
                        f"Allowed evidence_ids: {sorted(allowed_eids)}."
                    )
                else:
                    feedback = (
                        f"Previous output failed validation ({last_error}). "
                        f"Allowed evidence_ids are strictly: {sorted(allowed_eids)}. "
                        "Return valid JSON only."
                    )
                if attempt >= self._max_retries:
                    break

        raise ContractValidationError(
            f"Structured answer generation failed validation after {self._max_retries + 1} attempt(s): {last_error}"
        )

    @staticmethod
    def _parse_and_validate(raw_text: str, allowed_eids: set[str]) -> StructuredAnswerDraft:
        cleaned = strip_thinking_traces(raw_text)
        if not cleaned:
            raise ContractValidationError("Model returned empty output")
        try:
            parsed: Any = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            msg = str(exc)
            if "Unterminated string" in msg or "Expecting" in msg or not cleaned.rstrip().endswith("}"):
                raise ContractValidationError(
                    f"Model output appears truncated / incomplete JSON: {exc}"
                ) from exc
            raise ContractValidationError(f"Model output is not valid JSON: {exc}") from exc

        try:
            draft = StructuredAnswerDraft.model_validate(parsed)
        except ValidationError as exc:
            raise ContractValidationError(f"Model JSON failed schema validation: {exc}") from exc

        unknown_ids: list[str] = []
        for stmt in draft.statements:
            for eid in stmt.cited_evidence_ids:
                if eid not in allowed_eids:
                    unknown_ids.append(eid)
        if unknown_ids:
            raise ContractValidationError(
                f"Model cited unknown/unauthorized evidence_id(s): {sorted(set(unknown_ids))}"
            )
        return draft
