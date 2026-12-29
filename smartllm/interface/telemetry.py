"""Human-readable live session telemetry renderer (Slice 5a stub)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from smartllm.core.budget import BudgetSnapshot, CircuitBreakerState
from smartllm.types import (
    FailureLesson,
    GroundingSignal,
    NodeStatus,
    SearchNode,
    SessionRecord,
    SessionStatus,
)

_PAUSE_OPTIONS: tuple[str, ...] = (
    "(a) Stop and return best candidate",
    "(b) Add budget and widen search",
    "(c) Escalate to escalate_model",
)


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
    """Compute a structured TelemetrySnapshot from persisted session state."""
    pruned_nodes = 0
    dead_end_nodes = 0
    verified_nodes = 0
    best_node: SearchNode | None = None
    best_grounding: GroundingSignal | None = None

    for node in nodes:
        if node.status == NodeStatus.PRUNED:
            pruned_nodes += 1
        elif node.status == NodeStatus.DEAD_END:
            dead_end_nodes += 1
        elif node.status == NodeStatus.VERIFIED:
            verified_nodes += 1

        grounding = node.grounding
        if grounding is None or grounding.protected_path_violation:
            continue
        if best_grounding is None or grounding.rank_key() > best_grounding.rank_key():
            best_node = node
            best_grounding = grounding

    if max_lessons > 0:
        ordered_lessons = sorted(
            lessons,
            key=lambda lesson: lesson.occurrence_count,
            reverse=True,
        )[:max_lessons]
        top_lessons = tuple(
            f"[x{lesson.occurrence_count}] {lesson.root_cause_lesson}"
            for lesson in ordered_lessons
        )
    else:
        top_lessons = ()

    stagnation_warning: str | None = None
    pause_options: tuple[str, ...] = ()
    if session.status == SessionStatus.PAUSED_STAGNATION or (
        breaker is not None and breaker.tripped
    ):
        if breaker is not None:
            stagnation_warning = (
                "Circuit-breaker paused due to stagnation "
                f"({breaker.stagnant_iterations}/{breaker.window_k} non-improving iterations)."
            )
        else:
            stagnation_warning = (
                "Circuit-breaker paused due to stagnation "
                f"(window_k={session.stagnation_window_k})."
            )
        pause_options = _PAUSE_OPTIONS
    elif breaker is not None and breaker.stagnant_iterations > 0:
        remaining = max(0, breaker.window_k - breaker.stagnant_iterations)
        stagnation_warning = (
            f"Stagnation {breaker.stagnant_iterations}/{breaker.window_k} — "
            f"{remaining} more non-improving iteration(s) triggers circuit-breaker pause."
        )

    return TelemetrySnapshot(
        session_id=str(session.session_id),
        mode=session.mode.value,
        status=session.status.value,
        iteration=budget.iterations if budget is not None else session.iterations_completed,
        spent_usd=budget.total_usd if budget is not None else session.spent_usd,
        max_usd_budget=session.max_usd_budget,
        total_tokens=budget.total_tokens if budget is not None else session.spent_tokens,
        thought_tokens=(
            budget.thought_tokens if budget is not None else session.spent_thought_tokens
        ),
        active_compute_seconds=(
            budget.active_compute_seconds
            if budget is not None
            else session.active_compute_seconds
        ),
        max_wall_clock_minutes=session.max_wall_clock_minutes,
        explored_nodes=len(nodes),
        pruned_nodes=pruned_nodes,
        dead_end_nodes=dead_end_nodes,
        verified_nodes=verified_nodes,
        best_node_id=str(best_node.node_id) if best_node is not None else None,
        best_stage=best_grounding.stage_reached.value if best_grounding is not None else None,
        best_tier0_score=best_grounding.deterministic_score if best_grounding is not None else 0.0,
        best_passed_checks=best_grounding.passed_checks if best_grounding is not None else 0,
        best_total_checks=best_grounding.total_checks if best_grounding is not None else 0,
        marginal_score_delta=recent_score_delta,
        top_lessons=top_lessons,
        stagnation_warning=stagnation_warning,
        pause_options=pause_options,
    )


def _format_tokens(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}k"
    return str(tokens)


def _format_duration_seconds(seconds: float) -> str:
    total_secs = max(0, int(round(seconds)))
    mins, secs = divmod(total_secs, 60)
    return f"{mins:02d}m {secs:02d}s"


def render_telemetry(snapshot: TelemetrySnapshot) -> str:
    """Render concise human-readable CLI status block per DESIGN.md Section 4."""
    active_time = _format_duration_seconds(snapshot.active_compute_seconds)
    max_time = _format_duration_seconds(snapshot.max_wall_clock_minutes * 60.0)
    lines = [
        (
            f"Session: {snapshot.session_id} | Mode: {snapshot.mode} | "
            f"Status: {snapshot.status} (iter {snapshot.iteration})"
        ),
        (
            f"Budget : ${snapshot.spent_usd:.2f} / ${snapshot.max_usd_budget:.2f} | "
            f"{_format_tokens(snapshot.total_tokens)} tok "
            f"({_format_tokens(snapshot.thought_tokens)} thought) | "
            f"{active_time} / {max_time}"
        ),
        (
            f"Tree   : {snapshot.explored_nodes} explored | "
            f"{snapshot.pruned_nodes} pruned | "
            f"{snapshot.dead_end_nodes} dead-end | "
            f"{snapshot.verified_nodes} verified"
        ),
    ]

    if snapshot.best_node_id is not None:
        stage_label = snapshot.best_stage or "unknown"
        lines.append(
            f"Best   : node {snapshot.best_node_id} [{stage_label}] "
            f"Tier0={snapshot.best_tier0_score:.2f} "
            f"({snapshot.best_passed_checks}/{snapshot.best_total_checks} checks) | "
            f"Delta: {snapshot.marginal_score_delta:+.2f}"
        )
    else:
        lines.append(
            f"Best   : none | Tier0=0.00 (0/0 checks) | "
            f"Delta: {snapshot.marginal_score_delta:+.2f}"
        )

    if snapshot.top_lessons:
        lines.append("Lessons:")
        for lesson in snapshot.top_lessons:
            lines.append(f"  - {lesson}")
    else:
        lines.append("Lessons: none")

    if snapshot.stagnation_warning:
        lines.append(f"Warning: {snapshot.stagnation_warning}")

    if snapshot.pause_options:
        lines.append("Options:")
        for option in snapshot.pause_options:
            lines.append(f"  {option}")

    return "\n".join(lines)
