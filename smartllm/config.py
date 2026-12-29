"""Unified Pydantic v2 configuration schema, TOML loader, and presets (Slice 2 stub)."""

from __future__ import annotations

import tomllib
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
        if self.session.mode == EconomicMode.OVERNIGHT_LOCAL:
            return min(self.concurrency.max_concurrency, 2)
        return self.concurrency.max_concurrency


def preset_config(name: PresetName) -> SmartLLMConfig:
    """Return one of the built-in SmartLLM role presets."""
    helium_pricing = PricingConfig(
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        thought_per_1m_usd=2.50,
        cached_input_per_1m_usd=0.075,
    )
    flash_lite_pricing = PricingConfig(
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        thought_per_1m_usd=0.40,
        cached_input_per_1m_usd=0.025,
    )
    neon_pricing = PricingConfig(
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.0,
        thought_per_1m_usd=10.0,
        cached_input_per_1m_usd=0.31,
    )

    if name == "flash_effort_split":
        return SmartLLMConfig(
            session=SessionConfig(mode=EconomicMode.METERED_API),
            models=ModelsConfig(
                worker_model=RoleModelConfig(
                    model="gemini-helium",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.LOW,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=helium_pricing,
                ),
                critic_model=RoleModelConfig(
                    model="gemini-helium",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=helium_pricing,
                ),
                probe_model=RoleModelConfig(
                    model="gemini-helium",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=helium_pricing,
                ),
                compressor_model=RoleModelConfig(
                    model="gemini-3.5-flash-lite",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.MINIMAL,
                    max_output_tokens=2048,
                    supports_temperature_with_thinking=False,
                    pricing=flash_lite_pricing,
                ),
                escalate_model=RoleModelConfig(
                    model="gemini-4-neon",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=neon_pricing,
                ),
            ),
            embeddings=EmbeddingConfig(
                provider="google_genai",
                model="gemini-embedding-001",
                dimensions=1536,
                api_key_env="GEMINI_API_KEY",
            ),
        )

    if name == "hybrid_frontier_byok":
        frontier_byok_pricing = PricingConfig(
            input_per_1m_usd=2.0,
            output_per_1m_usd=8.0,
            thought_per_1m_usd=8.0,
            cached_input_per_1m_usd=0.50,
        )
        return SmartLLMConfig(
            session=SessionConfig(mode=EconomicMode.METERED_API),
            models=ModelsConfig(
                worker_model=RoleModelConfig(
                    model="gemini-helium",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.LOW,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=helium_pricing,
                ),
                critic_model=RoleModelConfig(
                    model="gemini-4-neon",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=neon_pricing,
                ),
                probe_model=RoleModelConfig(
                    model="gemini-4-neon",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=neon_pricing,
                ),
                compressor_model=RoleModelConfig(
                    model="gemini-3.5-flash-lite",
                    provider="google_genai",
                    api_key_env="GEMINI_API_KEY",
                    reasoning_effort=EffortLevel.MINIMAL,
                    max_output_tokens=2048,
                    supports_temperature_with_thinking=False,
                    pricing=flash_lite_pricing,
                ),
                escalate_model=RoleModelConfig(
                    model="o3",
                    provider="openai_compat",
                    base_url="https://api.openai.com/v1",
                    api_key_env="OPENAI_API_KEY",
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                    supports_temperature_with_thinking=False,
                    pricing=frontier_byok_pricing,
                ),
            ),
            embeddings=EmbeddingConfig(
                provider="google_genai",
                model="gemini-embedding-001",
                dimensions=1536,
                api_key_env="GEMINI_API_KEY",
            ),
        )

    if name == "overnight_local":
        local_base_url = "http://localhost:11434/v1"
        return SmartLLMConfig(
            session=SessionConfig(
                mode=EconomicMode.OVERNIGHT_LOCAL,
                max_usd_budget=0.0,
                max_total_tokens=5_000_000,
                max_wall_clock_minutes=480.0,
                max_iterations=200,
                stagnation_window_k=4,
            ),
            models=ModelsConfig(
                worker_model=RoleModelConfig(
                    model="qwen2.5-coder:32b",
                    provider="openai_compat",
                    base_url=local_base_url,
                    reasoning_effort=EffortLevel.LOW,
                    max_output_tokens=8192,
                ),
                critic_model=RoleModelConfig(
                    model="qwen2.5-coder:32b",
                    provider="openai_compat",
                    base_url=local_base_url,
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                ),
                probe_model=RoleModelConfig(
                    model="qwen2.5-coder:32b",
                    provider="openai_compat",
                    base_url=local_base_url,
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=4096,
                ),
                compressor_model=RoleModelConfig(
                    model="qwen2.5-coder:7b",
                    provider="openai_compat",
                    base_url=local_base_url,
                    reasoning_effort=EffortLevel.MINIMAL,
                    max_output_tokens=2048,
                ),
                escalate_model=RoleModelConfig(
                    model="qwen2.5-coder:32b",
                    provider="openai_compat",
                    base_url=local_base_url,
                    reasoning_effort=EffortLevel.HIGH,
                    max_output_tokens=8192,
                ),
            ),
            embeddings=EmbeddingConfig(
                provider="openai_compat",
                model="nomic-embed-text",
                dimensions=768,
                base_url=local_base_url,
                api_key_env=None,
            ),
            concurrency=ConcurrencyConfig(
                max_concurrency=1,
                default_branch_width=2,
                easy_branch_width=1,
                hard_branch_width=3,
            ),
        )

    raise ValueError(f"Unknown preset name: {name!r}")


def load_config(path: str | Path) -> SmartLLMConfig:
    """Load and validate a smartllm.toml file into SmartLLMConfig."""
    config_path = Path(path)
    with config_path.open("rb") as fh:
        data = tomllib.load(fh)
    return SmartLLMConfig.model_validate(data)
