"""PostgreSQL + pgvector implementation stub of SearchStore and FailureLedger.

Implementation notes for Slice 1:
- Use `psycopg_pool.AsyncConnectionPool` + `pgvector.psycopg.register_vector_async`.
- Apply `migrations/001_initial_schema.sql` via `init_schema()`.
- Keep `node_posteriors` updates atomic (`SELECT ... FOR UPDATE` or single SQL `UPDATE`)
  so parallel `GEN` worker results never lose updates.
- Query `failure_lessons` using cosine distance (`embedding <=> %s::vector`) scoped to
  `(run_id, domain)` (with optional cross-run transfer in Stage 2).
"""

from __future__ import annotations

from pathlib import Path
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

DEFAULT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "migrations" / "001_initial_schema.sql"
)


class PostgresSearchStore:
    """Async PostgreSQL + pgvector repository (Slice 1 stub)."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    @property
    def database_url(self) -> str:
        return self._database_url

    async def open(self) -> None:
        raise NotImplementedError("Slice 1: open AsyncConnectionPool and register pgvector.")

    async def close(self) -> None:
        raise NotImplementedError("Slice 1: close AsyncConnectionPool.")

    async def init_schema(self, migration_path: Path = DEFAULT_MIGRATION_PATH) -> None:
        raise NotImplementedError(
            f"Slice 1: execute DDL migration from {migration_path}."
        )

    async def create_run(
        self,
        task: TaskSpec,
        limits: BudgetLimits,
        difficulty: DifficultyTier | None = None,
    ) -> UUID:
        raise NotImplementedError("Slice 1: insert row into search_runs.")

    async def finish_run(
        self,
        run_id: UUID,
        status: str,
        stop_reason: str,
        best_node_id: UUID | None,
    ) -> None:
        raise NotImplementedError("Slice 1: update search_runs terminal state.")

    async def add_node(self, node: SearchNode) -> SearchNode:
        raise NotImplementedError(
            "Slice 1: insert into search_nodes and initialize node_posteriors row."
        )

    async def get_node(self, node_id: UUID) -> SearchNode | None:
        raise NotImplementedError("Slice 1: fetch search_nodes row by node_id.")

    async def list_children(self, parent_id: UUID) -> list[SearchNode]:
        raise NotImplementedError("Slice 1: list direct children of parent_id.")

    async def list_run_nodes(self, run_id: UUID) -> list[SearchNode]:
        raise NotImplementedError("Slice 1: list all nodes for run_id.")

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
    ) -> None:
        raise NotImplementedError("Slice 1: update evaluation columns on search_nodes.")

    async def get_posterior(self, node_id: UUID) -> NodePosterior:
        raise NotImplementedError("Slice 1: fetch node_posteriors row.")

    async def save_posterior(self, posterior: NodePosterior) -> None:
        raise NotImplementedError("Slice 1: persist updated GEN/CONT Beta posteriors.")

    async def record_usage(self, run_id: UUID, usage: UsageRecord) -> None:
        raise NotImplementedError(
            "Slice 1: insert into cost_ledger and increment search_runs totals."
        )

    async def append_event(self, event: RunEvent) -> None:
        raise NotImplementedError("Slice 1: insert into run_events.")

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson:
        raise NotImplementedError("Slice 1: upsert normalized lesson into failure_lessons.")

    async def query_similar(
        self,
        run_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLesson]:
        raise NotImplementedError("Slice 1: cosine similarity HNSW query on failure_lessons.")
