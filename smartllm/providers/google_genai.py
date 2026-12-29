"""Stateless Google Gemini Interactions API ModelClient adapter."""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors

from smartllm.providers.base import (
    ModelPricing,
    ModelRequest,
    ModelResponse,
    ProviderError,
    RateLimitError,
)
from smartllm.providers.openai_compat import _extract_retry_after, _field
from smartllm.types import EffortLevel, UsageRecord


def resolve_gemini_thinking_level(model: str, effort: EffortLevel) -> str:
    """Resolve SmartLLM EffortLevel to a model-supported Gemini thinking_level."""
    if effort is EffortLevel.MINIMAL and "flash-lite" not in model.lower():
        return EffortLevel.LOW.value
    return effort.value


def _map_google_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    status_str = str(getattr(exc, "status", "")).upper()
    msg_upper = str(exc).upper()
    if (
        code == 429
        or status_code == 429
        or "RESOURCE_EXHAUSTED" in status_str
        or "RESOURCE_EXHAUSTED" in msg_upper
        or "429" in status_str
    ):
        return RateLimitError(
            str(exc),
            retry_after_seconds=_extract_retry_after(_field(exc, "response")),
        )
    return ProviderError(str(exc))


def _extract_interaction_outputs(interaction: Any) -> tuple[str, str | None]:
    steps = _field(interaction, "steps") or []
    output_parts: list[str] = []
    thought_parts: list[str] = []

    for step in steps:
        step_type = _field(step, "type")
        if step_type == "model_output":
            content = _field(step, "content")
            if isinstance(content, str):
                output_parts.append(content)
            elif isinstance(content, (list, tuple)):
                for item in content:
                    if isinstance(item, str):
                        output_parts.append(item)
                    else:
                        item_text = _field(item, "text")
                        if isinstance(item_text, str):
                            output_parts.append(item_text)
        elif step_type == "thought":
            summary = _field(step, "summary")
            if isinstance(summary, str):
                thought_parts.append(summary)
            elif isinstance(summary, (list, tuple)):
                for item in summary:
                    if isinstance(item, str):
                        thought_parts.append(item)
                    else:
                        item_text = _field(item, "text")
                        if isinstance(item_text, str):
                            thought_parts.append(item_text)

    output_text = _field(interaction, "output_text")
    text = output_text if isinstance(output_text, str) and output_text else "".join(output_parts)
    reasoning_content = "\n".join(part for part in thought_parts if part) or None
    return text, reasoning_content


class GoogleGenAIModelClient:
    """Native google-genai Interactions API client with store=False."""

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

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def generate(self, request: ModelRequest) -> ModelResponse:
        client = self._get_client()

        generation_config: dict[str, Any] = {
            "max_output_tokens": request.max_output_tokens,
        }
        if request.effort is not None:
            generation_config["thinking_level"] = resolve_gemini_thinking_level(
                request.model, request.effort
            )
        elif request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.seed is not None:
            generation_config["seed"] = request.seed

        create_kwargs: dict[str, Any] = {
            "model": request.model,
            "input": request.assembled_prompt(),
            "store": False,
            "generation_config": generation_config,
        }
        if request.system_instruction is not None:
            create_kwargs["system_instruction"] = request.system_instruction
        if request.response_json_schema is not None:
            create_kwargs["response_format"] = request.response_json_schema

        create_fn = client.interactions.create
        started = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(create_fn):
                interaction = await create_fn(**create_kwargs)
            else:
                result = await asyncio.to_thread(create_fn, **create_kwargs)
                interaction = await result if inspect.isawaitable(result) else result
        except ProviderError:
            raise
        except genai_errors.APIError as exc:
            raise _map_google_error(exc) from exc
        except Exception as exc:
            raise _map_google_error(exc) from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        text, reasoning_content = _extract_interaction_outputs(interaction)
        usage_obj = _field(interaction, "usage")
        input_tokens = int(_field(usage_obj, "total_input_tokens") or 0)
        output_tokens = int(_field(usage_obj, "total_output_tokens") or 0)
        thought_tokens = int(_field(usage_obj, "total_thought_tokens") or 0)
        cached_tokens = int(_field(usage_obj, "total_cached_tokens") or 0)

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
            provider_interaction_id=_field(interaction, "id"),
        )
