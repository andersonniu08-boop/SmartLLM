"""Persistence DTOs and storage exceptions for Slice 1 (frozen public interface)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from smartllm.types import (
    FailureLesson,
    GroundingSignal,
    NodeStatus,
    SearchNode,
    SessionEvent,
    UsageRecord,
)


class StorageError(RuntimeError):
    """Base error raised by SmartLLM persistence backends."""


class SchemaDimensionMismatchError(StorageError):
    """Raised when Postgres schema_meta.embedding_dim disagrees with the configured dimension."""

    def __init__(self, expected_dim: int, actual_dim: int) -> None:
        self.expected_dim = expected_dim
        self.actual_dim = actual_dim
        super().__init__(
            f"Failure ledger embedding dimension mismatch: database has vector({actual_dim}), "
            f"but client requested vector({expected_dim})."
        )


class SessionNotFoundError(StorageError, KeyError):
    """Raised when a requested session_id does not exist in storage."""


class NodeNotFoundError(StorageError, KeyError):
    """Raised when a requested node_id does not exist in storage."""


@dataclass(frozen=True, slots=True)
class SessionCaps:
    """Hard resource caps stored on a session record."""

    max_usd_budget: float = 2.0
    max_total_tokens: int = 500_000
    max_wall_clock_minutes: float = 60.0
    max_iterations: int = 40
    stagnation_window_k: int = 3


@dataclass(frozen=True, slots=True)
class FailureLessonMatch:
    """Nearest-neighbor vector match returned from the pgvector Failure Ledger."""

    lesson: FailureLesson
    cosine_distance: float

    @property
    def similarity(self) -> float:
        return 1.0 - self.cosine_distance


@dataclass(frozen=True, slots=True)
class StepCheckpoint:
    """Atomic unit committed in a single database transaction per search step.

    Guarantees crash-safe checkpointing: either the node update, posterior update,
    usage accounting, failure lessons, session totals, and events all commit together
    or none of them do.
    """

    session_id: UUID
    node_id: UUID
    node: SearchNode | None = None
    status: NodeStatus | None = None
    grounding: GroundingSignal | None = None
    critic_score: float | None = None
    distilled_summary: str | None = None
    stagnation_count: int | None = None
    visit_count_delta: int = 0
    posterior_action: Literal["gen", "cont"] | None = None
    posterior_target_node_id: UUID | None = None
    posterior_reward: float | None = None
    usage_records: tuple[UsageRecord, ...] = ()
    failure_lessons: tuple[FailureLesson, ...] = ()
    events: tuple[SessionEvent, ...] = ()
    active_compute_seconds_delta: float = 0.0
    increment_iteration: bool = False
    best_node_id: UUID | None = None
    metadata: dict[str, str] = field(default_factory=dict)
