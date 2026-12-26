"""Local CPU DeBERTa NLI inference provider with dynamic id2label mapping."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError
from intelligence.verification.nli_provisioning import (
    PINNED_NLI_MODEL_ID,
    PINNED_NLI_REVISION,
    resolve_local_nli_snapshot,
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True, slots=True)
class NLIScore:
    """Raw and softmax-normalized 3-class NLI outputs for a (premise, hypothesis) pair."""

    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float
    raw_logits: tuple[float, float, float]
    predicted_label: str
    windowed: bool = False
    oversized_hypothesis: bool = False


class DebertaNLIProvider:
    """Lazy-initialized CPU NLI classifier using pinned local safetensors artifacts."""

    def __init__(
        self,
        *,
        model_id: str = PINNED_NLI_MODEL_ID,
        revision: str = PINNED_NLI_REVISION,
        local_files_only: bool = True,
        max_length: int = 512,
    ) -> None:
        if max_length < 64 or max_length > 512:
            raise ContractValidationError("NLI max_length must be in [64, 512]")
        self._model_id = model_id
        self._revision = revision
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_indices: dict[str, int] | None = None

    def _ensure_loaded(self) -> tuple[Any, Any, dict[str, int]]:
        if self._model is not None and self._tokenizer is not None and self._label_indices is not None:
            return self._tokenizer, self._model, self._label_indices

        snapshot_dir: Path = resolve_local_nli_snapshot(
            model_id=self._model_id,
            revision=self._revision,
            local_files_only=self._local_files_only,
        )
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:
            raise ProviderUnavailableError(
                "nli_verifier",
                f"PyTorch/Transformers unavailable for NLI verification: {exc}",
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(snapshot_dir),
                local_files_only=True,
                trust_remote_code=False,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(snapshot_dir),
                local_files_only=True,
                trust_remote_code=False,
            )
            model.to(torch.device("cpu"))
            model.eval()
        except Exception as exc:
            raise ProviderUnavailableError(
                "nli_verifier",
                f"Failed to load local NLI model '{self._model_id}': {exc}",
            ) from exc

        id2label = getattr(model.config, "id2label", None) or {}
        indices: dict[str, int] = {}
        for idx, raw_label in id2label.items():
            norm_label = str(raw_label).strip().lower()
            if norm_label in {"entailment", "contradiction", "neutral"}:
                indices[norm_label] = int(idx)

        if set(indices.keys()) != {"entailment", "contradiction", "neutral"}:
            raise ProviderUnavailableError(
                "nli_verifier",
                f"Invalid NLI model id2label mapping {id2label!r}; expected entailment/contradiction/neutral",
            )

        self._tokenizer = tokenizer
        self._model = model
        self._label_indices = indices
        return tokenizer, model, indices

    def score_pair(self, premise: str, hypothesis: str) -> NLIScore:
        return self.score_batch([(premise, hypothesis)], batch_size=1)[0]

    def score_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int = 16,
    ) -> list[NLIScore]:
        """Score (premise, hypothesis) pairs in deterministic order without silent truncation."""
        if not pairs:
            return []
        if batch_size < 1:
            raise ContractValidationError("batch_size must be >= 1")

        tokenizer, model, label_idx = self._ensure_loaded()
        results: list[NLIScore] = []

        for premise, hypothesis in pairs:
            if not premise.strip() or not hypothesis.strip():
                raise ContractValidationError("Premise and hypothesis must be non-empty")

            hyp_len = len(tokenizer.encode(hypothesis, add_special_tokens=False))
            if hyp_len + 16 >= self._max_length:
                results.append(
                    NLIScore(
                        entailment_prob=0.0,
                        contradiction_prob=0.0,
                        neutral_prob=1.0,
                        raw_logits=(0.0, 0.0, 0.0),
                        predicted_label="neutral",
                        windowed=False,
                        oversized_hypothesis=True,
                    )
                )
                continue

            full_len = len(
                tokenizer.encode(premise, hypothesis, add_special_tokens=True)
            )
            if full_len <= self._max_length:
                results.append(self._infer_windows([(premise, hypothesis)], tokenizer, model, label_idx, windowed=False))
            else:
                windows = self._split_premise_windows(premise, hypothesis, tokenizer)
                results.append(self._infer_windows(windows, tokenizer, model, label_idx, windowed=True))

        return results

    def _split_premise_windows(
        self, premise: str, hypothesis: str, tokenizer: Any
    ) -> list[tuple[str, str]]:
        sentences = [s.strip() for s in _SENTENCE_RE.split(premise) if s.strip()]
        if not sentences:
            sentences = [premise]

        windows: list[tuple[str, str]] = []
        current: list[str] = []
        for sent in sentences:
            candidate = " ".join(current + [sent])
            cand_len = len(tokenizer.encode(candidate, hypothesis, add_special_tokens=True))
            if cand_len <= self._max_length:
                current.append(sent)
            else:
                if current:
                    windows.append((" ".join(current), hypothesis))
                    current = [sent]
                else:
                    # Single sentence exceeds max_length: split by character half safely.
                    mid = max(1, len(sent) // 2)
                    windows.append((sent[:mid], hypothesis))
                    windows.append((sent[mid:], hypothesis))
                    current = []
        if current:
            windows.append((" ".join(current), hypothesis))
        return windows or [(premise[:500], hypothesis)]

    def _infer_windows(
        self,
        window_pairs: list[tuple[str, str]],
        tokenizer: Any,
        model: Any,
        label_idx: dict[str, int],
        *,
        windowed: bool,
    ) -> NLIScore:
        import torch

        try:
            encoded = tokenizer(
                [p for p, _ in window_pairs],
                [h for _, h in window_pairs],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits_tensor = model(**encoded).logits
                probs_tensor = torch.softmax(logits_tensor, dim=-1)
        except Exception as exc:
            raise ProviderUnavailableError("nli_verifier", f"NLI inference failed: {exc}") from exc

        e_i = label_idx["entailment"]
        c_i = label_idx["contradiction"]
        n_i = label_idx["neutral"]

        best_score: NLIScore | None = None
        for row_idx in range(len(window_pairs)):
            raw_row = logits_tensor[row_idx].tolist()
            prob_row = probs_tensor[row_idx].tolist()
            e_p = float(prob_row[e_i])
            c_p = float(prob_row[c_i])
            n_p = float(prob_row[n_i])
            logits_tuple = (float(raw_row[e_i]), float(raw_row[c_i]), float(raw_row[n_i]))

            if not all(math.isfinite(x) for x in (*logits_tuple, e_p, c_p, n_p)):
                raise ProviderUnavailableError("nli_verifier", "NLI model produced non-finite scores")

            label_map = {"entailment": e_p, "contradiction": c_p, "neutral": n_p}
            pred = max(label_map.items(), key=lambda kv: kv[1])[0]
            candidate = NLIScore(
                entailment_prob=e_p,
                contradiction_prob=c_p,
                neutral_prob=n_p,
                raw_logits=logits_tuple,
                predicted_label=pred,
                windowed=windowed,
                oversized_hypothesis=False,
            )
            if best_score is None:
                best_score = candidate
            elif candidate.contradiction_prob > best_score.contradiction_prob and candidate.contradiction_prob >= 0.5:
                # Conservative: if any window strongly contradicts, preserve contradiction.
                best_score = candidate
            elif best_score.contradiction_prob < 0.5 and candidate.entailment_prob > best_score.entailment_prob:
                best_score = candidate

        assert best_score is not None
        return best_score
