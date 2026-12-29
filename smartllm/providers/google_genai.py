"""Stateless Google Gemini Interactions API ModelClient adapter (Slice 2 stub)."""

from __future__ import annotations

from typing import Any

from smartllm.providers.base import ModelPricing, ModelRequest, ModelResponse
from smartllm.types import EffortLevel


def resolve_gemini_thinking_level(model: str, effort: EffortLevel) -> str:
    """Resolve SmartLLM EffortLevel to a model-supported Gemini thinking_level."""
    raise NotImplementedError("Slice 2: map EffortLevel to Gemini thinking_level.")


class GoogleGenAIModelClient:
    """Native google-genai Interactions API client with store=False (Slice 2 stub)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        pricing_by_model: dict[str, ModelPricing] | None = None,
        client: Any = None,
    ) -> None:
        self._api_key = api_key
        self._pricing_by_model = pricing_by_model or {}
        self._client = client

    @property
    def provider_name(self) -> str:
        return "google_genai"

    async def generate(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError(
            "Slice 2: call google-genai interactions.create(store=False), omit deprecated "
            "temperature on thinking models, and normalize total_thought_tokens/cached_tokens."
        )
