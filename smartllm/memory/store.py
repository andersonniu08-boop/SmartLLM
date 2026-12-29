"""Persistence protocols for the Search Tree, Posteriors, Failure Ledger, and Logs."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from smartllm.config import BudgetLimits
from smartllm.types import (
    DifficultyTier,
    FailureLesson,
    GroundingSignal,
    NodePosterior,
    NodeStatus,
    RunEvent,
    SearchNode,
    TaskSpec,
    UsageRecord,
)


class SearchStore(Protocol):
    """Relational persistence for search runs, tree nodes, posteriors, costs, and events."""

    async def create_run(
        self,
        task: TaskSpec,
        limits: BudgetLimits,
        difficulty: DifficultyTier | None = None,
    ) -> UUID: ...

    async def finish_run(
        self,
        run_id: UUID,
        status: str,
        stop_reason: str,
        best_node_id: UUID | None,
    ) -> None: ...

    async def add_node(self, node: SearchNode) -> SearchNode: ...

    async def get_node(self, node_id: UUID) -> SearchNode | None: ...

    async def list_children(self, parent_id: UUID) -> list[SearchNode]: ...

    async def list_run_nodes(self, run_id: UUID) -> list[SearchNode]: ...

    async def update_node_evaluation(
        self,
        node_id: UUID,
        *,
        status: NodeStatus | None = None,
        grounding: GroundingSignal | None = None,
        critic_score: float | None = None,
        distilled_summary: str | None = None,
        stagnation_count: int | None = None,
        tokens_spent_delta: int = 0,
    ) -> None: ...

    async def get_posterior(self, node_id: UUID) -> NodePosterior: ...

    async def save_posterior(self, posterior: NodePosterior) -> None: ...

    async def record_usage(self, run_id: UUID, usage: UsageRecord) -> None: ...

    async def append_event(self, event: RunEvent) -> None: ...


class FailureLedger(Protocol):
    """Semantic vector index over normalized dead-end failure lessons."""

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson: ...

    async def query_similar(
        self,
        run_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLesson]: ...
