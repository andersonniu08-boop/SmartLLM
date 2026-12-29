"""Embedding client adapters (Google Gemini & OpenAI-compatible) + L2 normalization."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Sequence
from typing import Any

import openai
from google import genai
from google.genai import errors as genai_errors

from smartllm.providers.base import EmbeddingTask, ProviderError
from smartllm.providers.google_genai import _map_google_error
from smartllm.providers.openai_compat import _field, _map_openai_error


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """L2-normalize an embedding vector for pgvector cosine/HNSW indexes."""
    if not vector:
        return ()
    floats = [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in floats))
    if norm == 0.0:
        return tuple(0.0 for _ in floats)
    return tuple(v / norm for v in floats)


class GoogleGenAIEmbeddingClient:
    """Google Gemini embed_content adapter."""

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

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        client = self._get_client()
        task_type = "RETRIEVAL_DOCUMENT" if task is EmbeddingTask.DOCUMENT else "RETRIEVAL_QUERY"
        config: dict[str, Any] = {
            "output_dimensionality": self._dimensions,
            "task_type": task_type,
        }
        embed_fn = client.models.embed_content
        try:
            if inspect.iscoroutinefunction(embed_fn):
                response = await embed_fn(model=self._model, contents=text, config=config)
            else:
                result = await asyncio.to_thread(
                    embed_fn,
                    model=self._model,
                    contents=text,
                    config=config,
                )
                response = await result if inspect.isawaitable(result) else result
        except ProviderError:
            raise
        except genai_errors.APIError as exc:
            raise _map_google_error(exc) from exc
        except Exception as exc:
            raise _map_google_error(exc) from exc

        embeddings = _field(response, "embeddings")
        if embeddings:
            values = _field(embeddings[0], "values")
        else:
            single = _field(response, "embedding")
            values = _field(single, "values") if single is not None else None
        if not values or len(values) != self._dimensions:
            actual = 0 if not values else len(values)
            raise ProviderError(
                f"Expected {self._dimensions}-dim embedding from {self._model}, got {actual}."
            )
        return l2_normalize(values)


class OpenAICompatEmbeddingClient:
    """OpenAI-compatible /v1/embeddings adapter for cloud or local servers."""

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

    def _get_client(self) -> Any:
        if self._async_client is None:
            resolved_key = self._api_key
            if resolved_key is None and self._base_url is not None:
                resolved_key = "local"
            self._async_client = openai.AsyncOpenAI(
                base_url=self._base_url,
                api_key=resolved_key,
            )
        return self._async_client

    async def embed(self, text: str, task: EmbeddingTask) -> tuple[float, ...]:
        del task  # OpenAI embeddings endpoint does not distinguish document vs query tasks.
        client = self._get_client()
        try:
            try:
                response = await client.embeddings.create(
                    model=self._model,
                    input=text,
                    dimensions=self._dimensions,
                )
            except (openai.BadRequestError, TypeError):
                response = await client.embeddings.create(
                    model=self._model,
                    input=text,
                )
            except openai.APIStatusError as exc:
                if exc.status_code == 400:
                    response = await client.embeddings.create(
                        model=self._model,
                        input=text,
                    )
                else:
                    raise
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_openai_error(exc) from exc

        data = _field(response, "data") or []
        if not data:
            raise ProviderError("OpenAI-compatible embeddings response contained no data.")
        values = _field(data[0], "embedding")
        if not values or len(values) != self._dimensions:
            actual = 0 if not values else len(values)
            raise ProviderError(
                f"Expected {self._dimensions}-dim embedding from {self._model}, got {actual}."
            )
        return l2_normalize(values)
