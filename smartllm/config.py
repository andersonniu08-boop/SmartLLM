"""Unified Pydantic v2 configuration schema, TOML loader, and presets (Slice 2 stub)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from smartllm.memory.models import SessionCaps
from smartllm.providers.base import ModelPricing
from smartllm.types import EconomicMode, EffortLevel, RoleSlot

PresetName = Literal["flash_effort_split", "hybrid_frontier_byok", "overnight_local"]


class PricingConfig(BaseModel):
    """Per-million-token USD pricing table for a configured model slot."""

    input_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_per_1m_usd: float = Field(default=0.0, ge=0.0)
    thought_per_1m_usd: float | None = Field(default=None, ge=0.0)
    cached_input_per_1m_usd: float = Field(default=0.0, ge=0.0)

    def to_model_pricing(self) -> ModelPricing:
        return ModelPricing(
            input_per_1m_usd=self.input_per_1m_usd,
            output_per_1m_usd=self.output_per_1m_usd,
            thought_per_1m_usd=self.thought_per_1m_usd,
            cached_input_per_1m_usd=self.cached_input_per_1m_usd,
        )


class RoleModelConfig(BaseModel):
    """Uniform model configuration for any of the 5 pluggable role slots."""

    model: str
    provider: str = "google_genai"
    base_url: str | None = None
    api_key_env: str | None = None
    reasoning_effort: EffortLevel | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=8192, gt=0)
    seed: int | None = None
    supports_temperature_with_thinking: bool = True
    pricing: PricingConfig = Field(default_factory=PricingConfig)


class ModelsConfig(BaseModel):
    """Five pluggable model role slots per DESIGN.md Layer 2."""

    worker_model: RoleModelConfig
    critic_model: RoleModelConfig
    probe_model: RoleModelConfig
    compressor_model: RoleModelConfig
    escalate_model: RoleModelConfig

    def for_slot(self, slot: RoleSlot) -> RoleModelConfig:
        return getattr(self, slot.value)  # type: ignore[no-any-return]


class EmbeddingConfig(BaseModel):
    """Embedding backend settings supporting both cloud and local OpenAI-compatible servers."""

    provider: str = "google_genai"
    model: str = "gemini-embedding-001"
    dimensions: int = Field(default=1536, gt=0)
    base_url: str | None = None
    api_key_env: str | None = "GEMINI_API_KEY"


class SessionConfig(BaseModel):
    """Session-level economic mode, hard caps, and stagnation circuit-breaker defaults."""

    mode: EconomicMode = EconomicMode.METERED_API
    max_usd_budget: float = Field(default=2.0, ge=0.0)
    max_total_tokens: int = Field(default=500_000, gt=0)
    max_wall_clock_minutes: float = Field(default=60.0, gt=0.0)
    max_iterations: int = Field(default=40, gt=0)
    stagnation_window_k: int = Field(default=3, gt=0)
    stagnation_epsilon: float = Field(default=1e-4, ge=0.0)

    def to_session_caps(self) -> SessionCaps:
        return SessionCaps(
            max_usd_budget=self.max_usd_budget,
            max_total_tokens=self.max_total_tokens,
            max_wall_clock_minutes=self.max_wall_clock_minutes,
            max_iterations=self.max_iterations,
            stagnation_window_k=self.stagnation_window_k,
        )


class ConcurrencyConfig(BaseModel):
    """Concurrency and rate-limit backoff settings."""

    max_concurrency: int = Field(default=6, gt=0)
    default_branch_width: int = Field(default=4, gt=0)
    easy_branch_width: int = Field(default=2, gt=0)
    hard_branch_width: int = Field(default=6, gt=0)
    max_retries: int = Field(default=4, ge=0)
    base_backoff_seconds: float = Field(default=1.0, gt=0.0)
    max_backoff_seconds: float = Field(default=30.0, gt=0.0)


class SmartLLMConfig(BaseModel):
    """Top-level SmartLLM configuration loaded from smartllm.toml or presets."""

    database_url: str = "postgresql://smartllm:smartllm@localhost:5432/smartllm"
    session: SessionConfig = Field(default_factory=SessionConfig)
    models: ModelsConfig
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    concurrency: ConcurrencyConfig = Field(default_factory=ConcurrencyConfig)
    event_log_path: str | None = None
    worktree_root: str | None = None

    def effective_max_concurrency(self) -> int:
        raise NotImplementedError(
            "Slice 2: cap concurrency to <=2 in overnight_local mode, use max_concurrency in API."
        )


def preset_config(name: PresetName) -> SmartLLMConfig:
    """Return one of the built-in SmartLLM role presets (Slice 2 stub)."""
    raise NotImplementedError(f"Slice 2: build preset config '{name}'.")


def load_config(path: str | Path) -> SmartLLMConfig:
    """Load and validate a smartllm.toml file into SmartLLMConfig (Slice 2 stub)."""
    raise NotImplementedError(f"Slice 2: load TOML configuration from {path}.")
