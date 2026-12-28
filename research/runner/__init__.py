"""P7-R5-A automated experimental execution engine."""

from research.runner.config import RunnerExperimentConfig
from research.runner.corpus_prep import PreparedCorpus, prepare_corpus_artifacts
from research.runner.executor import PipelineAdapters, build_synthetic_adapters, run_experiment

__all__ = [
    "PipelineAdapters",
    "PreparedCorpus",
    "RunnerExperimentConfig",
    "build_synthetic_adapters",
    "prepare_corpus_artifacts",
    "run_experiment",
]
