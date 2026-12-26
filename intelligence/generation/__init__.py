"""Structured answer generation interfaces, context builder, and Ollama generator."""

from intelligence.generation.context_builder import (
    BuiltEvidenceContext,
    EvidenceContextBuilder,
    estimate_qwen_tokens,
)
from intelligence.generation.interfaces import AnswerGenerator, UnimplementedAnswerGenerator
from intelligence.generation.prompts import PROMPT_VERSION, build_rag_prompts
from intelligence.generation.structured_generator import (
    OllamaAnswerGenerator,
    RawGeneratedStatement,
    StructuredAnswerDraft,
)

__all__ = [
    "PROMPT_VERSION",
    "AnswerGenerator",
    "BuiltEvidenceContext",
    "EvidenceContextBuilder",
    "OllamaAnswerGenerator",
    "RawGeneratedStatement",
    "StructuredAnswerDraft",
    "UnimplementedAnswerGenerator",
    "build_rag_prompts",
    "estimate_qwen_tokens",
]
