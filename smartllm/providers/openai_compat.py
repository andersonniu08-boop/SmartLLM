"""Stateless OpenAI-compatible ModelClient adapter."""

from __future__ import annotations

import math
import time
from typing import Any

import openai

from smartllm.providers.base import (
    ModelPricing,
    ModelRequest,
    ModelResponse,
    ProviderError,
    RateLimitError,
)
from smartllm.types import UsageRecord


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_retry_after(response: Any) -> float | None:
    headers = _field(response, "headers")
    if headers is None:
        return None
    raw = headers.get("retry-after") if hasattr(headers, "get") else None
    if raw is None and hasattr(headers, "get"):
        raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0.0 else None


def _map_openai_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, openai.RateLimitError):
        return RateLimitError(
            str(exc),
            retry_after_seconds=_extract_retry_after(getattr(exc, "response", None)),
        )
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code == 429:
            return RateLimitError(
                str(exc),
                retry_after_seconds=_extract_retry_after(getattr(exc, "response", None)),
            )
        return ProviderError(str(exc))
    if isinstance(exc, openai.OpenAIError):
        return ProviderError(str(exc))
    if getattr(exc, "status_code", None) == 429:
        return RateLimitError(
            str(exc),
            retry_after_seconds=_extract_retry_after(getattr(exc, "response", None)),
        )
    return ProviderError(str(exc))


class OpenAICompatModelClient:
    """OpenAI-compatible / local-server (vLLM, llama.cpp, Ollama) ModelClient."""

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

    def _get_client(self) -> Any:
        if self._async_client is None:
            resolved_key = self._api_key
            if resolved_key is None and self._base_url is not None:
                resolved_key = "local"
            self._async_client = openai.AsyncOpenAI(
                base_url=self._base_url,
                api_key=resolved_key,
                timeout=self._timeout_seconds,
            )
        return self._async_client

    async def generate(self, request: ModelRequest) -> ModelResponse:
        client = self._get_client()
        messages: list[dict[str, str]] = []
        if request.system_instruction:
            messages.append({"role": "system", "content": request.system_instruction})
        messages.append({"role": "user", "content": request.assembled_prompt()})

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_output_tokens,
        }
        if request.temperature is not None and (
            self._supports_temperature_with_thinking or request.effort is None
        ):
            kwargs["temperature"] = request.temperature
        if request.effort is not None:
            kwargs["reasoning_effort"] = request.effort.value
        if request.seed is not None:
            kwargs["seed"] = request.seed
        if request.response_json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "smartllm_output",
                    "schema": request.response_json_schema,
                    "strict": True,
                },
            }

        started = time.perf_counter()
        try:
            response = await client.chat.completions.create(**kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_openai_error(exc) from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        choices = _field(response, "choices") or []
        if not choices:
            raise ProviderError("OpenAI-compatible response contained no choices.")
        message = _field(choices[0], "message")
        text = _field(message, "content") or ""

        reasoning_content = _field(message, "reasoning_content")
        if reasoning_content is None:
            model_extra = _field(message, "model_extra")
            if isinstance(model_extra, dict):
                extra_reasoning = model_extra.get("reasoning_content")
                if isinstance(extra_reasoning, str):
                    reasoning_content = extra_reasoning

        usage_obj = _field(response, "usage")
        input_tokens = int(_field(usage_obj, "prompt_tokens") or 0)
        output_tokens = int(_field(usage_obj, "completion_tokens") or 0)
        comp_details = _field(usage_obj, "completion_tokens_details")
        thought_tokens = int(_field(comp_details, "reasoning_tokens") or 0)
        prompt_details = _field(usage_obj, "prompt_tokens_details")
        cached_tokens = int(_field(prompt_details, "cached_tokens") or 0)

        pricing = self._pricing_by_model.get(request.model, ModelPricing())
        usd_cost = pricing.estimate_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            cached_tokens=cached_tokens,
        )
        usage_record = UsageRecord(
            role_slot=request.role_slot,
            role=request.role,
            provider=self.provider_name,
            model=request.model,
            effort_level=request.effort,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            cached_tokens=cached_tokens,
            usd_cost=usd_cost,
            latency_ms=latency_ms,
            node_id=request.node_id,
        )
        return ModelResponse(
            text=text,
            usage=usage_record,
            reasoning_content=reasoning_content,
            provider_interaction_id=_field(response, "id"),
        )
