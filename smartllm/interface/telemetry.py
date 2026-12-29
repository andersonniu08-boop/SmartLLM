"""Human-readable live session telemetry renderer (Slice 5a stub)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from smartllm.core.budget import BudgetSnapshot, CircuitBreakerState
from smartllm.types import FailureLesson, SearchNode, SessionRecord


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Structured telemetry summary backing both CLI/TUI rendering and JSON output."""

    session_id: str
    mode: str
    status: str
    iteration: int
    spent_usd: float
    max_usd_budget: float
    total_tokens: int
    thought_tokens: int
    active_compute_seconds: float
    max_wall_clock_minutes: float
    explored_nodes: int
    pruned_nodes: int
    dead_end_nodes: int
    verified_nodes: int
    best_node_id: str | None
    best_stage: str | None
    best_tier0_score: float
    best_passed_checks: int
    best_total_checks: int
    marginal_score_delta: float
    top_lessons: tuple[str, ...]
    stagnation_warning: str | None = None
    pause_options: tuple[str, ...] = ()


def build_telemetry_snapshot(
    session: SessionRecord,
    nodes: Sequence[SearchNode],
    lessons: Sequence[FailureLesson] = (),
    *,
    budget: BudgetSnapshot | None = None,
    breaker: CircuitBreakerState | None = None,
    recent_score_delta: float = 0.0,
    max_lessons: int = 3,
) -> TelemetrySnapshot:
    """Compute a structured TelemetrySnapshot from persisted session state (Slice 5a stub)."""
    raise NotImplementedError("Slice 5a: compute TelemetrySnapshot from session, nodes, lessons.")


def render_telemetry(snapshot: TelemetrySnapshot) -> str:
    """Render concise human-readable CLI status block per DESIGN.md Section 4 (Slice 5a stub)."""
    raise NotImplementedError("Slice 5a: render human-readable telemetry string.")
