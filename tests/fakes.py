"""Deterministic zero-cost test fakes for Gate 1-3 unit and integration tests."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from smartllm.providers.base import (
    EmbeddingTask,
    ModelPricing,
    ModelRequest,
    ModelResponse,
    RateLimitError,
)
from smartllm.types import UsageRecord


@dataclass
class RecordedCall:
    request: ModelRequest
    attempt: int


class MockModelClient:
    """Deterministic zero-cost ModelClient with rate-limit injection and concurrency tracking."""

    def __init__(
        self,
        *,
        provider_name: str = "mock",
        responder: Callable[[ModelRequest, int], str] | None = None,
        pricing: ModelPricing | None = None,
        fail_with_rate_limit_times: int = 0,
        retry_after_seconds: float | None = 0.01,
        delay_seconds: float = 0.0,
        thought_tokens_per_call: int = 120,
        cached_tokens_per_call: int = 50,
    ) -> None:
        self._provider_name = provider_name
        self._responder = responder
        self._pricing = pricing or ModelPricing(
            input_per_1m_usd=0.5,
            output_per_1m_usd=2.0,
            thought_per_1m_usd=2.0,
            cached_input_per_1m_usd=0.1,
        )
        self._fail_remaining = fail_with_rate_limit_times
        self._retry_after_seconds = retry_after_seconds
        self._delay_seconds = delay_seconds
        self._thought_tokens_per_call = thought_tokens_per_call
        self._cached_tokens_per_call = cached_tokens_per_call
        self.calls: list[RecordedCall] = []
        self.active_in_flight = 0
        self.peak_in_flight = 0
        self._attempt_counter = 0

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self._attempt_counter += 1
        attempt = self._attempt_counter
        self.calls.append(RecordedCall(request=request, attempt=attempt))

        self.active_in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.active_in_flight)
        try:
            if self._delay_seconds > 0:
                await asyncio.sleep(self._delay_seconds)
            if self._fail_remaining > 0:
                self._fail_remaining -= 1
                raise RateLimitError(
                    "Simulated 429 rate limit",
                    retry_after_seconds=self._retry_after_seconds,
                )

            text = (
                self._responder(request, attempt)
                if self._responder is not None
                else f"mock-response:{request.role_slot.value}:{attempt}"
            )
            full_prompt = request.assembled_prompt()
            input_tokens = max(1, len(full_prompt) // 4)
            output_tokens = max(1, len(text) // 4)
            cached_tokens = min(self._cached_tokens_per_call, input_tokens)
            thought_tokens = self._thought_tokens_per_call if request.effort is not None else 0
            usd = self._pricing.estimate_usd(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thought_tokens=thought_tokens,
                cached_tokens=cached_tokens,
            )
            usage = UsageRecord(
                role_slot=request.role_slot,
                role=request.role,
                provider=self._provider_name,
                model=request.model,
                effort_level=request.effort,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thought_tokens=thought_tokens,
                cached_tokens=cached_tokens,
                usd_cost=usd,
                latency_ms=int(self._delay_seconds * 1000),
                node_id=request.node_id,
            )
            return ModelResponse(
                text=text,
                usage=usage,
                reasoning_content="mock reasoning trace" if thought_tokens > 0 else None,
                provider_interaction_id=f"mock-{attempt}",
            )
        finally:
            self.active_in_flight -= 1


@dataclass
class MockEmbeddingClient:
    """Deterministic bag-of-trigrams L2-normalized embedding provider ($0 cost)."""

    model: str = "mock-embed-v1"
    dim: int = 16
    calls: list[tuple[str, EmbeddingTask]] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def dimensions(self) -> int:
        return self.dim

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        self.calls.append((text, task))
        return deterministic_embedding(text, dim=self.dim)


def deterministic_embedding(text: str, *, dim: int = 16) -> tuple[float, ...]:
    """Produce a deterministic L2-normalized vector preserving lexical similarity."""
    buckets = [0.0] * dim
    normalized = " ".join(text.lower().split())
    if not normalized:
        buckets[0] = 1.0
        return tuple(buckets)
    tokens = normalized.split(" ")
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        buckets[idx] += sign
    norm = math.sqrt(sum(v * v for v in buckets))
    if norm == 0.0:
        buckets[0] = 1.0
        return tuple(buckets)
    return tuple(v / norm for v in buckets)
