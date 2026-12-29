"""Provider-agnostic ModelClient and EmbeddingClient protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from smartllm.types import EffortLevel, Role, UsageRecord


class EmbeddingTask(StrEnum):
    DOCUMENT = "document"
    QUERY = "query"


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """Stateless, bounded prompt request dispatched by the effort router."""

    role: Role
    model: str
    effort: EffortLevel
    prompt: str
    system_instruction: str | None = None
    max_output_tokens: int = 8192
    temperature: float | None = None
    seed: int | None = None
    response_json_schema: dict[str, Any] | None = None
    node_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Normalized model output with full token accounting (including thought tokens)."""

    text: str
    usage: UsageRecord
    provider_interaction_id: str | None = None
    thought_summary: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class ModelClient(Protocol):
    """Provider-agnostic async interface for text/reasoning generation."""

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
