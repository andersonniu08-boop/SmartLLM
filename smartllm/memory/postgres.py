"""PostgreSQL 17 + pgvector implementation of SearchStore and FailureLedger (Slice 1)."""

from __future__ import annotations

from pathlib import Path
from types import TracebackType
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

DEFAULT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "migrations" / "001_initial_schema.sql"
)


class PostgresSearchStore:
    """Async PostgreSQL 17 + pgvector repository (Slice 1 stub)."""

    def __init__(
        self,
        database_url: str,
        *,
        embedding_dim: int = 1536,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        self._database_url = database_url
        self._embedding_dim = embedding_dim
        self._min_pool_size = min_pool_size
        self._max_pool_size = max_pool_size

    @property
    def database_url(self) -> str:
        return self._database_url

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    async def open(self) -> None:
        raise NotImplementedError("Slice 1: open AsyncConnectionPool and register pgvector.")

    async def close(self) -> None:
        raise NotImplementedError("Slice 1: close AsyncConnectionPool.")

    async def __aenter__(self) -> PostgresSearchStore:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def init_schema(
        self,
        migration_path: Path = DEFAULT_MIGRATION_PATH,
        *,
        embedding_dim: int | None = None,
    ) -> None:
        raise NotImplementedError(
            f"Slice 1: run idempotent migration from {migration_path} with parameterized dim."
        )

    async def create_session(
        self,
        task: TaskSpec,
        caps: SessionCaps,
        *,
        mode: EconomicMode = EconomicMode.METERED_API,
        rubric_criteria: tuple[RubricCriterion, ...] = (),
        difficulty: DifficultyTier | None = None,
    ) -> SessionRecord:
        raise NotImplementedError("Slice 1: insert row into sessions.")

    async def get_session(self, session_id: UUID) -> SessionRecord | None:
        raise NotImplementedError("Slice 1: fetch session row by session_id.")

    async def update_session_status(
        self,
        session_id: UUID,
        status: SessionStatus,
        *,
        stop_reason: str | None = None,
        best_node_id: UUID | None = None,
    ) -> SessionRecord:
        raise NotImplementedError("Slice 1: update session lifecycle status.")

    async def extend_session_budget(
        self,
        session_id: UUID,
        *,
        add_usd: float = 0.0,
        add_tokens: int = 0,
        add_minutes: float = 0.0,
        add_iterations: int = 0,
        clear_pause_requested: bool = True,
    ) -> SessionRecord:
        raise NotImplementedError("Slice 1: increment session caps on resume.")

    async def set_pause_requested(self, session_id: UUID, requested: bool) -> None:
        raise NotImplementedError("Slice 1: toggle cross-process pause_requested flag.")

    async def is_pause_requested(self, session_id: UUID) -> bool:
        raise NotImplementedError("Slice 1: read cross-process pause_requested flag.")

    async def add_node(self, node: SearchNode) -> SearchNode:
        raise NotImplementedError(
            "Slice 1: insert search_nodes row and initialize node_posteriors row."
        )

    async def get_node(self, node_id: UUID) -> SearchNode | None:
        raise NotImplementedError("Slice 1: fetch search_nodes row by node_id.")

    async def list_children(self, parent_id: UUID) -> list[SearchNode]:
        raise NotImplementedError("Slice 1: list direct children of parent_id.")

    async def list_session_nodes(self, session_id: UUID) -> list[SearchNode]:
        raise NotImplementedError("Slice 1: list all nodes for session_id.")

    async def prune_subtree(self, node_id: UUID) -> list[UUID]:
        raise NotImplementedError("Slice 1: recursively mark node and descendants pruned.")

    async def checkpoint_step(self, checkpoint: StepCheckpoint) -> SessionRecord:
        raise NotImplementedError(
            "Slice 1: commit node, posterior, usage, lessons, events, and totals atomically."
        )

    async def get_posterior(self, node_id: UUID) -> NodePosterior:
        raise NotImplementedError("Slice 1: fetch separated GEN/CONT node_posteriors row.")

    async def update_gen_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        raise NotImplementedError("Slice 1: atomically update only gen_alpha/gen_beta/gen_pulls.")

    async def update_cont_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        raise NotImplementedError(
            "Slice 1: atomically update only cont_alpha/cont_beta/cont_pulls."
        )

    async def add_hint(
        self,
        session_id: UUID,
        guidance: str,
        *,
        node_id: UUID | None = None,
    ) -> SessionHint:
        raise NotImplementedError("Slice 1: insert human steering hint into session_hints.")

    async def list_hints(
        self,
        session_id: UUID,
        *,
        node_id: UUID | None = None,
    ) -> list[SessionHint]:
        raise NotImplementedError("Slice 1: list session hints ordered chronologically.")

    async def record_usage(self, session_id: UUID, usage: UsageRecord) -> None:
        raise NotImplementedError("Slice 1: insert cost_ledger row and update session totals.")

    async def list_usage(self, session_id: UUID) -> list[UsageRecord]:
        raise NotImplementedError("Slice 1: list cost_ledger rows for session_id.")

    async def append_event(self, event: SessionEvent) -> SessionEvent:
        raise NotImplementedError("Slice 1: insert session_events row and return with seq_id.")

    async def list_events(
        self,
        session_id: UUID,
        *,
        after_seq_id: int = 0,
        limit: int = 100,
    ) -> list[SessionEvent]:
        raise NotImplementedError("Slice 1: read session_events ordered by seq_id.")

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson:
        raise NotImplementedError(
            "Slice 1: upsert normalized lesson into failure_lessons with occurrence_count/node_ids."
        )

    async def query_similar(
        self,
        session_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLessonMatch]:
        raise NotImplementedError("Slice 1: top-k HNSW cosine similarity query on failure_lessons.")
