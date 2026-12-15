"""Deterministic synthetic test adapters for independent platform development.

NOTE: These adapters return synthetic test data ONLY and are NOT real AI inference.
"""

from intelligence.testing.adapters import (
    SYNTHETIC_SCENARIOS,
    DeterministicTestLLMProvider,
    DeterministicTestPDFExtractor,
    DeterministicTestQAPipeline,
    build_synthetic_answer_response,
    build_synthetic_ingestion_bundle,
)

__all__ = [
    "SYNTHETIC_SCENARIOS",
    "DeterministicTestLLMProvider",
    "DeterministicTestPDFExtractor",
    "DeterministicTestQAPipeline",
    "build_synthetic_answer_response",
    "build_synthetic_ingestion_bundle",
]
