"""Stateless OpenAI-compatible ModelClient adapter (Slice 2 stub)."""

from __future__ import annotations

from typing import Any

from smartllm.providers.base import ModelPricing, ModelRequest, ModelResponse


class OpenAICompatModelClient:
    """OpenAI-compatible / local-server (vLLM, llama.cpp, Ollama) ModelClient (Slice 2 stub)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        pricing_by_model: dict[str, ModelPricing] | None = None,
        supports_temperature_with_thinking: bool = True,
        timeout_seconds: float = 120.0,
        async_client: Any = None,
    ) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._pricing_by_model = pricing_by_model or {}
        self._supports_temperature_with_thinking = supports_temperature_with_thinking
        self._timeout_seconds = timeout_seconds
        self._async_client = async_client

    @property
    def provider_name(self) -> str:
        return "openai_compat"

    async def generate(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError(
            "Slice 2: call OpenAI-compatible chat completions, normalize reasoning_content "
            "and reasoning/cached tokens, omit temperature when unsupported."
        )
