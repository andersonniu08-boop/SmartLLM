"""Embedding client adapters (Google Gemini & OpenAI-compatible) + L2 normalization (Slice 2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from smartllm.providers.base import EmbeddingTask


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """L2-normalize an embedding vector for pgvector cosine/HNSW indexes."""
    raise NotImplementedError("Slice 2: L2-normalize dense vector.")


class GoogleGenAIEmbeddingClient:
    """Google Gemini embed_content adapter (Slice 2 stub)."""

    def __init__(
        self,
        *,
        model: str = "gemini-embedding-001",
        dimensions: int = 1536,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._api_key = api_key
        self._client = client

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        raise NotImplementedError(
            "Slice 2: call google-genai embed_content with output_dimensionality and L2 norm."
        )


class OpenAICompatEmbeddingClient:
    """OpenAI-compatible /v1/embeddings adapter for cloud or local servers (Slice 2 stub)."""

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        base_url: str | None = None,
        api_key: str | None = None,
        async_client: Any = None,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url
        self._api_key = api_key
        self._async_client = async_client

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        raise NotImplementedError(
            "Slice 2: call OpenAI-compatible embeddings endpoint and L2-normalize."
        )
