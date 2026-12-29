"""Token, thought-token, USD, wall-clock, and capability-ceiling budget tracker."""

from __future__ import annotations

import time
from dataclasses import dataclass

from smartllm.config import BudgetLimits
from smartllm.types import UsageRecord


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    """Point-in-time resource consumption and ceiling diagnostics."""

    total_tokens: int
    thought_tokens: int
    total_usd: float
    elapsed_seconds: float
    iterations: int
    best_score: float
    exhausted: bool
    stop_reason: str | None = None


class BudgetTracker:
    """Tracks exact cost (including hidden thinking tokens) and detects stagnation."""

    def __init__(self, limits: BudgetLimits) -> None:
        self._limits = limits
        self._started_at = time.monotonic()
        self._total_tokens = 0
        self._thought_tokens = 0
        self._total_usd = 0.0
        self._iterations = 0
        self._best_score = 0.0
        self._score_history: list[tuple[int, float]] = [(0, 0.0)]

    @property
    def limits(self) -> BudgetLimits:
        return self._limits

    def record_usage(self, usage: UsageRecord) -> None:
        self._total_tokens += usage.total_tokens
        self._thought_tokens += usage.thought_tokens
        self._total_usd += usage.usd_cost

    def record_iteration(self, best_score: float) -> None:
        self._iterations += 1
        if best_score > self._best_score:
            self._best_score = best_score
        self._score_history.append((self._total_tokens, self._best_score))

    def snapshot(self) -> BudgetSnapshot:
        elapsed = time.monotonic() - self._started_at
        stop_reason: str | None = None
        if self._total_tokens >= self._limits.max_total_tokens:
            stop_reason = "token_budget_exhausted"
        elif self._total_usd >= self._limits.max_usd_budget:
            stop_reason = "usd_budget_exhausted"
        elif elapsed >= self._limits.max_wall_clock_seconds:
            stop_reason = "wall_clock_exhausted"
        elif self._iterations >= self._limits.max_iterations:
            stop_reason = "max_iterations_reached"

        return BudgetSnapshot(
            total_tokens=self._total_tokens,
            thought_tokens=self._thought_tokens,
            total_usd=self._total_usd,
            elapsed_seconds=elapsed,
            iterations=self._iterations,
            best_score=self._best_score,
            exhausted=stop_reason is not None,
            stop_reason=stop_reason,
        )

    def marginal_gain_per_10k_tokens(self, window: int = 3) -> float | None:
        """Compute recent score gain per 10k total tokens for ceiling detection."""
        if len(self._score_history) <= window:
            return None
        old_tokens, old_score = self._score_history[-window - 1]
        cur_tokens, cur_score = self._score_history[-1]
        delta_tokens = cur_tokens - old_tokens
        if delta_tokens <= 0:
            return None
        return ((cur_score - old_score) / delta_tokens) * 10_000.0
