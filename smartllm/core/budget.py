"""Budget controller and diminishing-returns stagnation circuit breaker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from smartllm.memory.models import SessionCaps
from smartllm.types import STAGE_ORDER, EconomicMode, UsageRecord, VerificationStage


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
    """Tracks exact cost (incl. thought/cached tokens) and active compute time."""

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
        if not math.isfinite(caps.max_usd_budget) or caps.max_usd_budget < 0.0:
            raise ValueError(
                f"caps.max_usd_budget must be finite and >= 0, got {caps.max_usd_budget}."
            )
        if not math.isfinite(caps.max_wall_clock_minutes) or caps.max_wall_clock_minutes < 0.0:
            raise ValueError(
                "caps.max_wall_clock_minutes must be finite and >= 0, "
                f"got {caps.max_wall_clock_minutes}."
            )
        if not math.isfinite(initial_usd) or initial_usd < 0.0:
            raise ValueError(f"initial_usd must be finite and >= 0, got {initial_usd}.")
        if not math.isfinite(initial_active_seconds) or initial_active_seconds < 0.0:
            raise ValueError(
                f"initial_active_seconds must be finite and >= 0, got {initial_active_seconds}."
            )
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
        if not math.isfinite(usage.usd_cost) or usage.usd_cost < 0.0:
            raise ValueError(f"usage.usd_cost must be finite and >= 0, got {usage.usd_cost}.")
        self._total_tokens += usage.total_tokens
        self._thought_tokens += usage.thought_tokens
        self._cached_tokens += usage.cached_tokens
        self._total_usd += usage.usd_cost

    def add_active_compute_seconds(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"seconds must be finite and >= 0, got {seconds}.")
        self._active_compute_seconds += seconds

    def record_iteration(self) -> None:
        self._iterations += 1

    def extend_budget(
        self,
        *,
        add_usd: float = 0.0,
        add_tokens: int = 0,
        add_minutes: float = 0.0,
        add_iterations: int = 0,
    ) -> None:
        if (
            not math.isfinite(add_usd)
            or not math.isfinite(add_minutes)
            or add_usd < 0.0
            or add_tokens < 0
            or add_minutes < 0.0
            or add_iterations < 0
        ):
            raise ValueError("Budget extension deltas must be finite and non-negative.")
        self._caps = SessionCaps(
            max_usd_budget=self._caps.max_usd_budget + add_usd,
            max_total_tokens=self._caps.max_total_tokens + add_tokens,
            max_wall_clock_minutes=self._caps.max_wall_clock_minutes + add_minutes,
            max_iterations=self._caps.max_iterations + add_iterations,
            stagnation_window_k=self._caps.stagnation_window_k,
        )

    def has_escalation_headroom(self, min_usd_headroom: float = 0.05) -> bool:
        if not math.isfinite(min_usd_headroom) or min_usd_headroom < 0.0:
            raise ValueError(
                f"min_usd_headroom must be finite and >= 0, got {min_usd_headroom}."
            )
        snap = self.snapshot()
        if snap.exhausted:
            return False
        if self._mode == EconomicMode.METERED_API and self._caps.max_usd_budget > 0.0:
            return (self._caps.max_usd_budget - self._total_usd) >= min_usd_headroom
        return True

    def snapshot(self) -> BudgetSnapshot:
        stop_reason: str | None = None
        if self._caps.max_usd_budget > 0.0 and self._total_usd >= self._caps.max_usd_budget:
            stop_reason = "usd_budget_exhausted"
        elif self._total_tokens >= self._caps.max_total_tokens:
            stop_reason = "token_budget_exhausted"
        elif self._active_compute_seconds >= self._caps.max_wall_clock_minutes * 60.0:
            stop_reason = "wall_clock_exhausted"
        elif self._iterations >= self._caps.max_iterations:
            stop_reason = "max_iterations_reached"

        remaining_usd = (
            max(0.0, self._caps.max_usd_budget - self._total_usd)
            if self._caps.max_usd_budget > 0.0
            else 0.0
        )
        remaining_tokens = max(0, self._caps.max_total_tokens - self._total_tokens)
        remaining_minutes = max(
            0.0,
            self._caps.max_wall_clock_minutes - (self._active_compute_seconds / 60.0),
        )
        return BudgetSnapshot(
            total_tokens=self._total_tokens,
            thought_tokens=self._thought_tokens,
            cached_tokens=self._cached_tokens,
            total_usd=self._total_usd,
            active_compute_seconds=self._active_compute_seconds,
            iterations=self._iterations,
            exhausted=stop_reason is not None,
            stop_reason=stop_reason,
            remaining_usd=remaining_usd,
            remaining_tokens=remaining_tokens,
            remaining_minutes=remaining_minutes,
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
        if window_k < 1:
            raise ValueError(f"window_k must be >= 1, got {window_k}.")
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon}.")
        self._window_k = window_k
        self._epsilon = epsilon
        self._stagnant_iterations = 0
        self._tripped = False
        self._best_stage: VerificationStage | None = None
        self._best_passed_checks = 0
        self._best_score = 0.0
        self._seen_error_signatures: set[str] = set()
        self._last_reason = ""

    @property
    def window_k(self) -> int:
        return self._window_k

    def observe(self, signal: IterationSignal) -> CircuitBreakerState:
        if not math.isfinite(signal.best_score):
            raise ValueError(f"signal.best_score must be finite, got {signal.best_score}.")
        prev_best_stage = self._best_stage
        at_or_above_best_stage = (
            prev_best_stage is None
            or STAGE_ORDER[signal.stage_reached] >= STAGE_ORDER[prev_best_stage]
        )

        stage_improved = (
            prev_best_stage is None
            or STAGE_ORDER[signal.stage_reached] > STAGE_ORDER[prev_best_stage]
            or (
                signal.stage_reached == prev_best_stage
                and signal.passed_checks > self._best_passed_checks
            )
        )
        new_assertion_uncovered = at_or_above_best_stage and any(
            bool(sig) and sig not in self._seen_error_signatures
            for sig in signal.error_signatures
        )
        score_improved = signal.best_score > self._best_score + self._epsilon

        if (
            prev_best_stage is None
            or STAGE_ORDER[signal.stage_reached] > STAGE_ORDER[prev_best_stage]
        ):
            self._best_stage = signal.stage_reached
            self._best_passed_checks = signal.passed_checks
        elif signal.stage_reached == prev_best_stage:
            self._best_passed_checks = max(self._best_passed_checks, signal.passed_checks)

        if signal.best_score > self._best_score:
            self._best_score = signal.best_score

        if at_or_above_best_stage:
            for sig in signal.error_signatures:
                if sig:
                    self._seen_error_signatures.add(sig)

        reasons: list[str] = []
        if stage_improved:
            reasons.append("stage_improved")
        if new_assertion_uncovered:
            reasons.append("new_error_signature")
        if score_improved:
            reasons.append("score_improved")

        if reasons:
            self._stagnant_iterations = 0
            self._tripped = False
            self._last_reason = "+".join(reasons)
        else:
            self._stagnant_iterations += 1
            self._tripped = self._stagnant_iterations >= self._window_k
            self._last_reason = (
                f"stagnant ({self._stagnant_iterations}/{self._window_k})"
            )

        return self.state()

    def reset(self) -> None:
        self._stagnant_iterations = 0
        self._tripped = False
        self._last_reason = "reset"

    def state(self) -> CircuitBreakerState:
        return CircuitBreakerState(
            stagnant_iterations=self._stagnant_iterations,
            window_k=self._window_k,
            tripped=self._tripped,
            best_stage=self._best_stage,
            best_passed_checks=self._best_passed_checks,
            best_score=self._best_score,
            seen_error_signatures=frozenset(self._seen_error_signatures),
            last_reason=self._last_reason,
        )
