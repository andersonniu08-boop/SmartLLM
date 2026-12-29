"""Persistence protocols for Sessions, Search Tree, Posteriors, Failure Ledger, and Logs.

Frozen public interface for Stage 1 — Part 1 (Slice 1).
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from smartllm.memory.models import FailureLessonMatch, SessionCaps, StepCheckpoint
from smartllm.types import (
    DifficultyTier,
    EconomicMode,
    FailureLesson,
    NodePosterior,
    RubricCriterion,
    SearchNode,
    SessionEvent,
    SessionHint,
    SessionRecord,
    SessionStatus,
    TaskSpec,
    UsageRecord,
)


class SearchStore(Protocol):
    """Relational persistence for sessions, tree nodes, posteriors, hints, costs, and events."""

    async def create_session(
        self,
        task: TaskSpec,
        caps: SessionCaps,
        *,
        mode: EconomicMode = EconomicMode.METERED_API,
        rubric_criteria: tuple[RubricCriterion, ...] = (),
        difficulty: DifficultyTier | None = None,
    ) -> SessionRecord: ...

    async def get_session(self, session_id: UUID) -> SessionRecord | None: ...

    async def update_session_status(
        self,
        session_id: UUID,
        status: SessionStatus,
        *,
        stop_reason: str | None = None,
        best_node_id: UUID | None = None,
    ) -> SessionRecord: ...

    async def extend_session_budget(
        self,
        session_id: UUID,
        *,
        add_usd: float = 0.0,
        add_tokens: int = 0,
        add_minutes: float = 0.0,
        add_iterations: int = 0,
        clear_pause_requested: bool = True,
    ) -> SessionRecord: ...

    async def set_pause_requested(self, session_id: UUID, requested: bool) -> None: ...

    async def is_pause_requested(self, session_id: UUID) -> bool: ...

    async def add_node(self, node: SearchNode) -> SearchNode: ...

    async def get_node(self, node_id: UUID) -> SearchNode | None: ...

    async def list_children(self, parent_id: UUID) -> list[SearchNode]: ...

    async def list_session_nodes(self, session_id: UUID) -> list[SearchNode]: ...

    async def prune_subtree(self, node_id: UUID) -> list[UUID]: ...

    async def checkpoint_step(self, checkpoint: StepCheckpoint) -> SessionRecord: ...

    async def get_posterior(self, node_id: UUID) -> NodePosterior: ...

    async def update_gen_posterior(self, node_id: UUID, reward: float) -> NodePosterior: ...

    async def update_cont_posterior(self, node_id: UUID, reward: float) -> NodePosterior: ...

    async def add_hint(
        self,
        session_id: UUID,
        guidance: str,
        *,
        node_id: UUID | None = None,
    ) -> SessionHint: ...

    async def list_hints(
        self,
        session_id: UUID,
        *,
        node_id: UUID | None = None,
    ) -> list[SessionHint]: ...

    async def record_usage(self, session_id: UUID, usage: UsageRecord) -> None: ...

    async def list_usage(self, session_id: UUID) -> list[UsageRecord]: ...

    async def append_event(self, event: SessionEvent) -> SessionEvent: ...

    async def list_events(
        self,
        session_id: UUID,
        *,
        after_seq_id: int = 0,
        limit: int = 100,
    ) -> list[SessionEvent]: ...


class FailureLedger(Protocol):
    """Semantic vector index over normalized dead-end failure lessons."""

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson: ...

    async def query_similar(
        self,
        session_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLessonMatch]: ...
