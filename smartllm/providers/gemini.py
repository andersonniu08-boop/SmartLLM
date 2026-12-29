"""Google Gemini Interactions API & Embeddings provider stub (google-genai >= 3.8.0).

Implementation notes for Slice 2:
- Use `google.genai.Client()` with the Interactions API (`client.interactions.create`)
  and `store=False` so SmartLLM owns all search-tree state externally.
- Map `EffortLevel` -> `generation_config={"thinking_level": ...}`. Note that
  `gemini-helium` supports `low`, `medium`, `high` (fall back `minimal` -> `low`),
  while `gemini-3.5-flash-lite` supports `minimal`, `low`, `medium`, `high`.
- Capture `interaction.usage.total_input_tokens`, `total_output_tokens`,
  `total_thought_tokens`, and `total_cached_tokens` into `UsageRecord`.
- Avoid sending deprecated `temperature` in Interactions `generation_config` on
  Gemini thinking models; rely on orthogonal strategy templates + optional `seed`.
- For `GeminiEmbeddingClient`, use `client.models.embed_content` with
  `gemini-embedding-001` (`output_dimensionality=1536`, `task_type=RETRIEVAL_DOCUMENT`
  vs `RETRIEVAL_QUERY`) and L2-normalize vectors when `dimensions < 3072`.
"""

from __future__ import annotations

import math

from smartllm.config import ConcurrencyConfig, ProviderConfig
from smartllm.providers.base import EmbeddingTask, ModelRequest, ModelResponse
from smartllm.types import EffortLevel


def l2_normalize(vector: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """L2-normalize an embedding vector for cosine/dot-product pgvector indexes."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return tuple(0.0 for _ in vector)
    return tuple(v / norm for v in vector)


def resolve_gemini_thinking_level(model: str, effort: EffortLevel) -> str:
    """Resolve SmartLLM EffortLevel to a model-supported Gemini thinking_level."""
    if effort is EffortLevel.MINIMAL and "flash-lite" not in model:
        return "low"
    return effort.value


class GeminiModelClient:
    """Google Gemini Interactions API implementation of ModelClient (Slice 2 stub)."""

    def __init__(
        self,
        config: ProviderConfig | None = None,
        concurrency: ConcurrencyConfig | None = None,
    ) -> None:
        self._config = config or ProviderConfig()
        self._concurrency = concurrency or ConcurrencyConfig()

    @property
    def provider_name(self) -> str:
        return "gemini"

    async def generate(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError(
            "Slice 2: implement async Google Gemini Interactions API call via google-genai."
        )


class GeminiEmbeddingClient:
    """Google Gemini embeddings implementation of EmbeddingClient (Slice 2 stub)."""

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self._config = config or ProviderConfig()

    @property
    def model_name(self) -> str:
        return self._config.embedding_model

    @property
    def dimensions(self) -> int:
        return self._config.embedding_dim

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        raise NotImplementedError(
            "Slice 2: implement async embed_content call via google-genai with L2 normalization."
        )
