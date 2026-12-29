"""Budget controller and diminishing-returns stagnation circuit breaker (Slice 2 stub)."""

from __future__ import annotations

from dataclasses import dataclass

from smartllm.memory.models import SessionCaps
from smartllm.types import EconomicMode, UsageRecord, VerificationStage


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    """Point-in-time resource consumption and cap diagnostics."""

    total_tokens: int
    thought_tokens: int
    cached_tokens: int
    total_usd: float
    active_compute_seconds: float
    iterations: int
    exhausted: bool
    stop_reason: str | None = None
    remaining_usd: float = 0.0
    remaining_tokens: int = 0
    remaining_minutes: float = 0.0


class BudgetController:
    """Tracks exact cost (incl. thought/cached tokens) and active compute time (Slice 2 stub)."""

    def __init__(
        self,
        caps: SessionCaps,
        mode: EconomicMode = EconomicMode.METERED_API,
        *,
        initial_tokens: int = 0,
        initial_thought_tokens: int = 0,
        initial_cached_tokens: int = 0,
        initial_usd: float = 0.0,
        initial_active_seconds: float = 0.0,
        initial_iterations: int = 0,
    ) -> None:
        self._caps = caps
        self._mode = mode
        self._total_tokens = initial_tokens
        self._thought_tokens = initial_thought_tokens
        self._cached_tokens = initial_cached_tokens
        self._total_usd = initial_usd
        self._active_compute_seconds = initial_active_seconds
        self._iterations = initial_iterations

    @property
    def caps(self) -> SessionCaps:
        return self._caps

    @property
    def mode(self) -> EconomicMode:
        return self._mode

    def record_usage(self, usage: UsageRecord) -> None:
        raise NotImplementedError("Slice 2: accumulate tokens, thought_tokens, cached_tokens, usd.")

    def add_active_compute_seconds(self, seconds: float) -> None:
        raise NotImplementedError("Slice 2: accumulate active compute time excluding paused time.")

    def record_iteration(self) -> None:
        raise NotImplementedError("Slice 2: increment completed iteration counter.")

    def extend_budget(
        self,
        *,
        add_usd: float = 0.0,
        add_tokens: int = 0,
        add_minutes: float = 0.0,
        add_iterations: int = 0,
    ) -> None:
        raise NotImplementedError("Slice 2: extend hard caps on session resume.")

    def has_escalation_headroom(self, min_usd_headroom: float = 0.05) -> bool:
        raise NotImplementedError(
            "Slice 2: verify remaining budget headroom before escalation."
        )

    def snapshot(self) -> BudgetSnapshot:
        raise NotImplementedError(
            "Slice 2: evaluate hard caps (USD, tokens, active wall-clock minutes, iterations)."
        )


@dataclass(frozen=True, slots=True)
class IterationSignal:
    """Observable progress metrics emitted at the end of a search iteration."""

    stage_reached: VerificationStage
    passed_checks: int = 0
    error_signatures: tuple[str, ...] = ()
    best_score: float = 0.0


@dataclass(frozen=True, slots=True)
class CircuitBreakerState:
    """Snapshot of diminishing-returns stagnation state."""

    stagnant_iterations: int
    window_k: int
    tripped: bool
    best_stage: VerificationStage | None
    best_passed_checks: int
    best_score: float
    seen_error_signatures: frozenset[str]
    last_reason: str = ""


class StagnationCircuitBreaker:
    """Diminishing-returns circuit breaker triggering paused_stagnation after K flat iterations.

    Resets stagnant count ONLY when an iteration achieves at least one of:
      1. Higher `stage_reached`, or same `stage_reached` with strictly higher `passed_checks`.
      2. An unseen non-empty `error_signature` at `stage_reached >= best_stage` (or first iter).
      3. `best_score > previous_best_score + epsilon`.
    """

    def __init__(self, *, window_k: int = 3, epsilon: float = 1e-4) -> None:
        self._window_k = window_k
        self._epsilon = epsilon

    @property
    def window_k(self) -> int:
        return self._window_k

    def observe(self, signal: IterationSignal) -> CircuitBreakerState:
        raise NotImplementedError("Slice 2: update circuit breaker state from IterationSignal.")

    def reset(self) -> None:
        raise NotImplementedError("Slice 2: reset stagnant counter (e.g. after user widen/hint).")

    def state(self) -> CircuitBreakerState:
        raise NotImplementedError("Slice 2: return current CircuitBreakerState.")
