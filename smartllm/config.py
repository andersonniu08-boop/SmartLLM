"""Configuration models and environment defaults for SmartLLM."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from smartllm.types import EffortLevel, Role


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    """Hard stopping bounds for an anytime search run."""

    max_total_tokens: int = 500_000
    max_usd_budget: float = 2.00
    max_wall_clock_seconds: float = 600.0
    max_iterations: int = 40
    stagnation_prune_threshold: int = 3
    min_marginal_gain_per_10k_tokens: float = 0.01


@dataclass(frozen=True, slots=True)
class ConcurrencyConfig:
    """Rate-limit and parallel worker bounds."""

    max_concurrency: int = 6
    default_branch_width: int = 4
    easy_branch_width: int = 2
    hard_branch_width: int = 6
    max_retries: int = 4
    base_backoff_seconds: float = 1.0


@dataclass(frozen=True, slots=True)
class RoleModelPolicy:
    """Model + reasoning effort assignment for a specific SmartLLM role."""

    model: str
    effort: EffortLevel
    max_output_tokens: int = 8192
    temperature: float | None = None


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Provider settings for the default model and embedding clients."""

    provider_name: str = "gemini"
    default_model: str = "gemini-helium"
    compressor_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 1536
    api_key_env: str = "GEMINI_API_KEY"
    store_interactions: bool = False


def default_role_policies(
    default_model: str = "gemini-helium",
    compressor_model: str = "gemini-3.5-flash-lite",
) -> dict[Role, RoleModelPolicy]:
    """Default role-to-effort mapping per DESIGN.md Layer 2."""
    return {
        Role.PLANNER: RoleModelPolicy(model=default_model, effort=EffortLevel.HIGH),
        Role.EXPANDER: RoleModelPolicy(model=default_model, effort=EffortLevel.LOW),
        Role.ESCALATION_WORKER: RoleModelPolicy(model=default_model, effort=EffortLevel.HIGH),
        Role.COMPRESSOR: RoleModelPolicy(
            model=compressor_model,
            effort=EffortLevel.MINIMAL,
            max_output_tokens=2048,
        ),
        Role.PROBE_SYNTHESIZER: RoleModelPolicy(model=default_model, effort=EffortLevel.HIGH),
        Role.CRITIC: RoleModelPolicy(model=default_model, effort=EffortLevel.HIGH),
    }


@dataclass(frozen=True, slots=True)
class SmartLLMConfig:
    """Top-level SmartLLM runtime configuration."""

    database_url: str = "postgresql://smartllm:smartllm@localhost:5432/smartllm"
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    budget: BudgetLimits = field(default_factory=BudgetLimits)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    role_policies: dict[Role, RoleModelPolicy] = field(default_factory=default_role_policies)
    event_log_path: str | None = None
    worktree_root: str | None = None

    @classmethod
    def from_env(cls) -> SmartLLMConfig:
        """Build configuration from SMARTLLM_* environment variables."""
        default_model = os.getenv("SMARTLLM_DEFAULT_MODEL", "gemini-helium")
        compressor_model = os.getenv("SMARTLLM_COMPRESSOR_MODEL", "gemini-3.5-flash-lite")
        return cls(
            database_url=os.getenv(
                "SMARTLLM_DATABASE_URL",
                "postgresql://smartllm:smartllm@localhost:5432/smartllm",
            ),
            provider=ProviderConfig(
                default_model=default_model,
                compressor_model=compressor_model,
                embedding_model=os.getenv("SMARTLLM_EMBEDDING_MODEL", "gemini-embedding-001"),
                embedding_dim=int(os.getenv("SMARTLLM_EMBEDDING_DIM", "1536")),
            ),
            budget=BudgetLimits(
                max_total_tokens=int(os.getenv("SMARTLLM_MAX_TOTAL_TOKENS", "500000")),
                max_usd_budget=float(os.getenv("SMARTLLM_MAX_USD_BUDGET", "2.00")),
                max_wall_clock_seconds=float(
                    os.getenv("SMARTLLM_MAX_WALL_CLOCK_SECONDS", "600.0")
                ),
            ),
            concurrency=ConcurrencyConfig(
                max_concurrency=int(os.getenv("SMARTLLM_MAX_CONCURRENCY", "6")),
                default_branch_width=int(os.getenv("SMARTLLM_DEFAULT_BRANCH_WIDTH", "4")),
            ),
            role_policies=default_role_policies(
                default_model=default_model,
                compressor_model=compressor_model,
            ),
            event_log_path=os.getenv("SMARTLLM_EVENT_LOG_PATH"),
            worktree_root=os.getenv("SMARTLLM_WORKTREE_ROOT"),
        )
