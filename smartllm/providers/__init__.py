"""Provider-agnostic model and embedding clients."""

from smartllm.providers.base import (
    EmbeddingClient,
    EmbeddingTask,
    ModelClient,
    ModelPricing,
    ModelRequest,
    ModelResponse,
    ProviderError,
    RateLimitError,
)
from smartllm.providers.embeddings import (
    GoogleGenAIEmbeddingClient,
    OpenAICompatEmbeddingClient,
    l2_normalize,
)
from smartllm.providers.google_genai import GoogleGenAIModelClient, resolve_gemini_thinking_level
from smartllm.providers.openai_compat import OpenAICompatModelClient

__all__ = [
    "EmbeddingClient",
    "EmbeddingTask",
    "GoogleGenAIEmbeddingClient",
    "GoogleGenAIModelClient",
    "ModelClient",
    "ModelPricing",
    "ModelRequest",
    "ModelResponse",
    "OpenAICompatEmbeddingClient",
    "OpenAICompatModelClient",
    "ProviderError",
    "RateLimitError",
    "l2_normalize",
    "resolve_gemini_thinking_level",
]
