"""Local Ollama LLM provider using bounded loopback HTTP calls."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from intelligence.config.settings import ModelProviderConfig
from intelligence.pipeline.errors import ContractValidationError, ProviderUnavailableError

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def validate_loopback_ollama_url(base_url: str) -> str:
    """Validate that the configured Ollama endpoint is an unauthenticated loopback HTTP URL."""
    if not base_url or not isinstance(base_url, str):
        raise ContractValidationError("Ollama base_url must be a non-empty string")
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ContractValidationError(
            f"Unsupported Ollama URL scheme {parsed.scheme!r}; only http/https loopback allowed"
        )
    if parsed.username or parsed.password:
        raise ContractValidationError("Embedded credentials are not allowed in Ollama base_url")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ContractValidationError(
            f"Non-loopback Ollama host {host!r} rejected; local-private inference requires loopback"
        )
    return base_url.strip().rstrip("/")


def strip_thinking_traces(text: str) -> str:
    """Remove any <think>...</think> blocks so internal reasoning is never exposed."""
    return _THINK_TAG_RE.sub("", text).strip()


@dataclass(frozen=True, slots=True)
class OllamaGenerationResult:
    """Raw structured response plus Ollama timing/token telemetry."""

    content: str
    model: str
    prompt_eval_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None


class OllamaLLMProvider:
    """Concrete local Ollama provider implementing LLMProvider."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._transport = transport

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelProviderConfig,
        model_id: str | None = None,
        *,
        format_schema: dict[str, Any] | str | None = "json",
    ) -> str:
        """Return raw structured model output string from local Ollama /api/chat."""
        return self.generate_structured_with_metrics(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=config,
            model_id=model_id,
            format_schema=format_schema,
        ).content

    def generate_structured_with_metrics(
        self,
        system_prompt: str,
        user_prompt: str,
        config: ModelProviderConfig,
        model_id: str | None = None,
        *,
        format_schema: dict[str, Any] | str | None = "json",
    ) -> OllamaGenerationResult:
        """Execute bounded local Ollama /api/chat request and return content + telemetry."""
        if not system_prompt or not system_prompt.strip():
            raise ContractValidationError("system_prompt must be non-empty")
        if not user_prompt or not user_prompt.strip():
            raise ContractValidationError("user_prompt must be non-empty")

        base_url = validate_loopback_ollama_url(config.base_url)
        target_model = (model_id or config.generator_model_id).strip()
        if not target_model:
            raise ContractValidationError("Target Ollama model_id must be non-empty")

        options: dict[str, Any] = {
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
            "temperature": config.temperature,
        }
        if config.seed is not None:
            options["seed"] = config.seed

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": config.think,
            "options": options,
        }
        if format_schema is not None:
            payload["format"] = format_schema

        endpoint = f"{base_url}/api/chat"
        try:
            with httpx.Client(
                timeout=httpx.Timeout(config.timeout_seconds),
                follow_redirects=False,
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = client.post(endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "ollama",
                f"Ollama request timed out after {config.timeout_seconds}s for model '{target_model}'.",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "ollama",
                f"Local Ollama service unavailable at {base_url}: {exc}",
            ) from exc

        if 300 <= response.status_code < 400:
            raise ProviderUnavailableError(
                "ollama",
                f"Unexpected HTTP redirect ({response.status_code}) from Ollama endpoint {endpoint}.",
            )

        if response.status_code == 404:
            raise ProviderUnavailableError(
                "ollama",
                f"Ollama model '{target_model}' or endpoint not found (HTTP 404).",
            )

        if response.status_code >= 400:
            detail = response.text.strip()[:300]
            if "not found" in detail.lower():
                raise ProviderUnavailableError(
                    "ollama",
                    f"Ollama model '{target_model}' is not available locally: {detail}",
                )
            raise ProviderUnavailableError(
                "ollama",
                f"Ollama returned HTTP {response.status_code}: {detail}",
            )

        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderUnavailableError(
                "ollama",
                f"Ollama returned malformed JSON response: {exc}",
            ) from exc

        if not isinstance(data, dict):
            raise ProviderUnavailableError("ollama", "Ollama response payload must be a JSON object")

        if isinstance(data.get("error"), str) and data["error"].strip():
            raise ProviderUnavailableError("ollama", f"Ollama error: {data['error'].strip()}")

        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderUnavailableError(
                "ollama",
                "Ollama response missing string message.content",
            )

        cleaned = strip_thinking_traces(message["content"])
        if not cleaned:
            raise ProviderUnavailableError(
                "ollama",
                f"Ollama model '{target_model}' returned empty content",
            )

        return OllamaGenerationResult(
            content=cleaned,
            model=str(data.get("model") or target_model),
            prompt_eval_count=_opt_int(data.get("prompt_eval_count")),
            eval_count=_opt_int(data.get("eval_count")),
            total_duration_ns=_opt_int(data.get("total_duration")),
            load_duration_ns=_opt_int(data.get("load_duration")),
            prompt_eval_duration_ns=_opt_int(data.get("prompt_eval_duration")),
            eval_duration_ns=_opt_int(data.get("eval_duration")),
        )


def _opt_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None
