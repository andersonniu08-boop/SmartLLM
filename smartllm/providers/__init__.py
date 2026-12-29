"""Provider-agnostic model and embedding clients."""

from smartllm.providers.base import (
    EmbeddingClient,
    EmbeddingTask,
    ModelClient,
    ModelRequest,
    ModelResponse,
)
from smartllm.providers.gemini import GeminiEmbeddingClient, GeminiModelClient

__all__ = [
    "EmbeddingClient",
    "EmbeddingTask",
    "GeminiEmbeddingClient",
    "GeminiModelClient",
    "ModelClient",
    "ModelRequest",
    "ModelResponse",
]
