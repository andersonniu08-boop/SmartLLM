"""Provider-agnostic ModelClient, EmbeddingClient, pricing, and error contracts.

Frozen public interface for Stage 1 — Part 1 (Slice 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from smartllm.types import EffortLevel, Role, RoleSlot, UsageRecord


class EmbeddingTask(StrEnum):
    DOCUMENT = "document"
    QUERY = "query"


class ProviderError(RuntimeError):
    """Base error raised by LLM or embedding providers."""


class RateLimitError(ProviderError):
    """Raised on HTTP 429 / quota throttling so callers can apply backoff."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Per-million-token pricing table for USD cost calculation."""

    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0
    thought_per_1m_usd: float | None = None
    cached_input_per_1m_usd: float = 0.0

    def estimate_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> float:
        """Compute USD cost with uncached input, cached input, output, and thought tokens."""
        billable_uncached = max(0, input_tokens - cached_tokens)
        thought_rate = (
            self.thought_per_1m_usd
            if self.thought_per_1m_usd is not None
            else self.output_per_1m_usd
        )
        return (
            (billable_uncached / 1_000_000.0) * self.input_per_1m_usd
            + (cached_tokens / 1_000_000.0) * self.cached_input_per_1m_usd
            + (output_tokens / 1_000_000.0) * self.output_per_1m_usd
            + (thought_tokens / 1_000_000.0) * thought_rate
        )


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """Stateless, bounded prompt request dispatched by the role router.

    `shared_prefix` holds byte-stable task/repo context placed before `prompt`
    to maximize API prompt caching and local KV-cache prefix reuse.
    """

    role_slot: RoleSlot
    role: Role
    model: str
    prompt: str
    shared_prefix: str = ""
    effort: EffortLevel | None = None
    system_instruction: str | None = None
    max_output_tokens: int = 8192
    temperature: float | None = None
    seed: int | None = None
    response_json_schema: dict[str, Any] | None = None
    node_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def assembled_prompt(self) -> str:
        """Return deterministic concatenation of shared_prefix + prompt."""
        if not self.shared_prefix:
            return self.prompt
        return f"{self.shared_prefix}\n\n{self.prompt}"


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Normalized model output with full token accounting (including thought tokens)."""

    text: str
    usage: UsageRecord
    reasoning_content: str | None = None
    provider_interaction_id: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class ModelClient(Protocol):
    """Provider-agnostic async interface for stateless text/reasoning generation."""

    @property
    def provider_name(self) -> str: ...

    async def generate(self, request: ModelRequest) -> ModelResponse: ...


class EmbeddingClient(Protocol):
    """Provider-agnostic async interface for L2-normalized dense embeddings."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]: ...
