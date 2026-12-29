"""PostgreSQL 17 + pgvector implementation of SearchStore and FailureLedger (Slice 1)."""

from __future__ import annotations

import asyncio
import math
import weakref
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import TracebackType
from typing import Any, Literal
from uuid import UUID, uuid4

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg import errors as pg_errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from smartllm.memory.models import (
    FailureLessonMatch,
    NodeNotFoundError,
    SchemaDimensionMismatchError,
    SessionCaps,
    SessionNotFoundError,
    StepCheckpoint,
)
from smartllm.types import (
    ActionOrigin,
    DifficultyTier,
    DiffStat,
    EconomicMode,
    EffortLevel,
    FailureLesson,
    GroundingSignal,
    NodePosterior,
    NodeStatus,
    Role,
    RoleSlot,
    RubricCriterion,
    SearchNode,
    SessionEvent,
    SessionHint,
    SessionRecord,
    SessionStatus,
    StateRef,
    TaskSpec,
    UsageRecord,
    VerificationStage,
)

DEFAULT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "migrations" / "001_initial_schema.sql"
)

_EMBEDDING_PLACEHOLDER = "{{EMBEDDING_DIM}}"

_SESSION_COLUMNS = """
    session_id,
    task_id,
    domain,
    task_spec_json,
    rubric_json,
    mode,
    difficulty_tier,
    status,
    pause_requested,
    stop_reason,
    best_node_id,
    max_usd_budget,
    max_total_tokens,
    max_wall_clock_minutes,
    max_iterations,
    stagnation_window_k,
    spent_tokens,
    spent_thought_tokens,
    spent_usd,
    active_compute_seconds,
    iterations_completed,
    created_at,
    updated_at
"""

_NODE_COLUMNS = """
    n.node_id,
    n.session_id,
    n.parent_id,
    n.depth,
    n.state_ref,
    n.state_meta_json,
    n.hypothesis,
    n.strategy_tag,
    n.action_origin,
    n.status,
    n.visit_count,
    n.stagnation_count,
    n.distilled_summary,
    n.diff_stat_json,
    n.grounding_json,
    n.critic_score,
    n.tokens_spent,
    n.created_at,
    s.domain AS session_domain
"""

_POSTERIOR_COLUMNS = """
    node_id,
    gen_alpha,
    gen_beta,
    gen_pulls,
    cont_alpha,
    cont_beta,
    cont_pulls
"""

_LESSON_COLUMNS = """
    lesson_id,
    session_id,
    domain,
    hypothesis,
    error_signature,
    root_cause_lesson,
    embedding_model,
    embedding,
    occurrence_count,
    node_ids,
    created_at
"""


def _validate_positive_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"embedding_dim must be a positive integer, got {dim!r}")
    return dim


def _rubric_to_dict(criterion: RubricCriterion) -> dict[str, Any]:
    return {
        "criterion_id": criterion.criterion_id,
        "description": criterion.description,
        "required": criterion.required,
        "verification_source": criterion.verification_source,
    }


def _dict_to_rubric(data: dict[str, Any]) -> RubricCriterion:
    return RubricCriterion(
        criterion_id=str(data["criterion_id"]),
        description=str(data["description"]),
        required=bool(data.get("required", True)),
        verification_source=str(data.get("verification_source", "")),
    )


def _task_to_dict(task: TaskSpec) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "domain": task.domain,
        "prompt": task.prompt,
        "repo_path": task.repo_path,
        "base_ref": task.base_ref,
        "verify_commands": list(task.verify_commands),
        "protected_paths": list(task.protected_paths),
        "rubric_criteria": [_rubric_to_dict(item) for item in task.rubric_criteria],
        "metadata": dict(task.metadata),
    }


def _dict_to_task(data: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_id=str(data["task_id"]),
        domain=str(data["domain"]),
        prompt=str(data["prompt"]),
        repo_path=data.get("repo_path"),
        base_ref=str(data.get("base_ref", "HEAD")),
        verify_commands=tuple(str(cmd) for cmd in data.get("verify_commands", ())),
        protected_paths=tuple(str(pat) for pat in data.get("protected_paths", ())),
        rubric_criteria=tuple(_dict_to_rubric(item) for item in data.get("rubric_criteria", ())),
        metadata=dict(data.get("metadata") or {}),
    )


def _diff_stat_to_dict(diff_stat: DiffStat) -> dict[str, Any]:
    return {
        "files_changed": diff_stat.files_changed,
        "insertions": diff_stat.insertions,
        "deletions": diff_stat.deletions,
        "changed_paths": list(diff_stat.changed_paths),
    }


def _dict_to_diff_stat(data: dict[str, Any] | None) -> DiffStat:
    if not data:
        return DiffStat()
    return DiffStat(
        files_changed=int(data.get("files_changed", 0)),
        insertions=int(data.get("insertions", 0)),
        deletions=int(data.get("deletions", 0)),
        changed_paths=tuple(str(path) for path in data.get("changed_paths", ())),
    )


def _grounding_to_dict(grounding: GroundingSignal) -> dict[str, Any]:
    return {
        "passed_all": grounding.passed_all,
        "stage_reached": grounding.stage_reached.value,
        "deterministic_score": grounding.deterministic_score,
        "passed_checks": grounding.passed_checks,
        "total_checks": grounding.total_checks,
        "error_signature": grounding.error_signature,
        "error_excerpt": grounding.error_excerpt,
        "diff_lines": grounding.diff_lines,
        "diff_stat": (
            _diff_stat_to_dict(grounding.diff_stat) if grounding.diff_stat is not None else None
        ),
        "protected_path_violation": grounding.protected_path_violation,
        "timed_out": grounding.timed_out,
        "command_outputs": dict(grounding.command_outputs),
    }


def _dict_to_grounding(data: dict[str, Any] | None) -> GroundingSignal | None:
    if data is None:
        return None
    raw_diff_stat = data.get("diff_stat")
    return GroundingSignal(
        passed_all=bool(data["passed_all"]),
        stage_reached=VerificationStage(str(data["stage_reached"])),
        deterministic_score=float(data["deterministic_score"]),
        passed_checks=int(data.get("passed_checks", 0)),
        total_checks=int(data.get("total_checks", 0)),
        error_signature=str(data.get("error_signature", "")),
        error_excerpt=str(data.get("error_excerpt", "")),
        diff_lines=int(data.get("diff_lines", 0)),
        diff_stat=_dict_to_diff_stat(raw_diff_stat) if raw_diff_stat is not None else None,
        protected_path_violation=bool(data.get("protected_path_violation", False)),
        timed_out=bool(data.get("timed_out", False)),
        command_outputs={
            str(k): str(v) for k, v in dict(data.get("command_outputs") or {}).items()
        },
    )


def _row_to_session(row: dict[str, Any]) -> SessionRecord:
    raw_difficulty = row["difficulty_tier"]
    return SessionRecord(
        session_id=row["session_id"],
        task_spec=_dict_to_task(row["task_spec_json"]),
        mode=EconomicMode(str(row["mode"])),
        status=SessionStatus(str(row["status"])),
        rubric_criteria=tuple(_dict_to_rubric(item) for item in (row["rubric_json"] or ())),
        difficulty_tier=(
            DifficultyTier(str(raw_difficulty)) if raw_difficulty is not None else None
        ),
        max_usd_budget=float(row["max_usd_budget"]),
        max_total_tokens=int(row["max_total_tokens"]),
        max_wall_clock_minutes=float(row["max_wall_clock_minutes"]),
        max_iterations=int(row["max_iterations"]),
        stagnation_window_k=int(row["stagnation_window_k"]),
        pause_requested=bool(row["pause_requested"]),
        best_node_id=row["best_node_id"],
        stop_reason=row["stop_reason"],
        spent_tokens=int(row["spent_tokens"]),
        spent_thought_tokens=int(row["spent_thought_tokens"]),
        spent_usd=float(row["spent_usd"]),
        active_compute_seconds=float(row["active_compute_seconds"]),
        iterations_completed=int(row["iterations_completed"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_node(row: dict[str, Any]) -> SearchNode:
    return SearchNode(
        node_id=row["node_id"],
        session_id=row["session_id"],
        parent_id=row["parent_id"],
        depth=int(row["depth"]),
        state_ref=StateRef(
            ref_id=str(row["state_ref"]),
            domain=str(row["session_domain"]),
            metadata=dict(row["state_meta_json"] or {}),
        ),
        hypothesis=str(row["hypothesis"]),
        strategy_tag=str(row["strategy_tag"]),
        action_origin=ActionOrigin(str(row["action_origin"])),
        status=NodeStatus(str(row["status"])),
        visit_count=int(row["visit_count"]),
        stagnation_count=int(row["stagnation_count"]),
        distilled_summary=str(row["distilled_summary"]),
        diff_stat=_dict_to_diff_stat(row["diff_stat_json"]),
        grounding=_dict_to_grounding(row["grounding_json"]),
        critic_score=(float(row["critic_score"]) if row["critic_score"] is not None else None),
        tokens_spent=int(row["tokens_spent"]),
        created_at=row["created_at"],
    )


def _row_to_posterior(row: dict[str, Any]) -> NodePosterior:
    return NodePosterior(
        node_id=row["node_id"],
        gen_alpha=float(row["gen_alpha"]),
        gen_beta=float(row["gen_beta"]),
        gen_pulls=int(row["gen_pulls"]),
        cont_alpha=float(row["cont_alpha"]),
        cont_beta=float(row["cont_beta"]),
        cont_pulls=int(row["cont_pulls"]),
    )


def _decode_embedding(raw: Any) -> tuple[float, ...]:
    if isinstance(raw, Vector):
        return tuple(float(v) for v in raw.to_list())
    if isinstance(raw, str):
        return tuple(float(v) for v in Vector.from_text(raw).to_list())
    return tuple(float(v) for v in raw)


def _row_to_lesson(row: dict[str, Any]) -> FailureLesson:
    return FailureLesson(
        lesson_id=row["lesson_id"],
        session_id=row["session_id"],
        domain=str(row["domain"]),
        hypothesis=str(row["hypothesis"]),
        error_signature=str(row["error_signature"]),
        root_cause_lesson=str(row["root_cause_lesson"]),
        embedding_model=str(row["embedding_model"]),
        embedding=_decode_embedding(row["embedding"]),
        occurrence_count=int(row["occurrence_count"]),
        node_ids=tuple(row["node_ids"] or ()),
        created_at=row["created_at"],
    )


class PostgresSearchStore:
    """Async PostgreSQL 17 + pgvector repository implementing SearchStore and FailureLedger."""

    def __init__(
        self,
        database_url: str,
        *,
        embedding_dim: int = 1536,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        self._database_url = database_url
        self._embedding_dim = _validate_positive_dim(embedding_dim)
        if min_pool_size < 0:
            raise ValueError(f"min_pool_size must be >= 0, got {min_pool_size}")
        if max_pool_size < max(1, min_pool_size):
            raise ValueError(f"max_pool_size ({max_pool_size}) must be >= max(1, min_pool_size)")
        self._min_pool_size = min_pool_size
        self._max_pool_size = max_pool_size
        self._pool: AsyncConnectionPool[AsyncConnection[Any]] | None = None
        self._pool_lock = asyncio.Lock()
        self._registered_conns: weakref.WeakSet[AsyncConnection[Any]] = weakref.WeakSet()

    @property
    def database_url(self) -> str:
        return self._database_url

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    async def _register_vector_on_conn(self, conn: AsyncConnection[Any]) -> None:
        try:
            await register_vector_async(conn)
            self._registered_conns.add(conn)
        finally:
            if not conn.autocommit and not conn.closed:
                await conn.rollback()

    async def _configure_connection(self, conn: AsyncConnection[Any]) -> None:
        # Extension may not exist yet before init_schema() creates it.
        with suppress(psycopg.ProgrammingError):
            await self._register_vector_on_conn(conn)

    async def open(self) -> None:
        """Open the async connection pool and register pgvector codecs."""
        async with self._pool_lock:
            if self._pool is not None and not self._pool.closed:
                return
            pool: AsyncConnectionPool[AsyncConnection[Any]] = AsyncConnectionPool(
                conninfo=self._database_url,
                min_size=self._min_pool_size,
                max_size=self._max_pool_size,
                open=False,
                configure=self._configure_connection,
            )
            await pool.open(wait=True)
            self._pool = pool

    async def close(self) -> None:
        """Close the async connection pool."""
        async with self._pool_lock:
            if self._pool is not None:
                await self._pool.close()
                self._pool = None
            self._registered_conns.clear()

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

    @asynccontextmanager
    async def _connection(
        self, *, register_vector: bool = True
    ) -> AsyncIterator[AsyncConnection[Any]]:
        if self._pool is None or self._pool.closed:
            await self.open()
        assert self._pool is not None
        async with self._pool.connection() as conn:
            if register_vector and conn not in self._registered_conns:
                await self._register_vector_on_conn(conn)
            yield conn

    def _validate_embedding(self, embedding: Sequence[float]) -> Vector:
        if len(embedding) != self._embedding_dim:
            raise ValueError(
                f"Expected embedding of dimension {self._embedding_dim}, got {len(embedding)}"
            )
        values: list[float] = []
        for component in embedding:
            val = float(component)
            if not math.isfinite(val):
                raise ValueError("Embedding components must be finite floats.")
            values.append(val)
        return Vector(values)

    async def init_schema(
        self,
        migration_path: Path = DEFAULT_MIGRATION_PATH,
        *,
        embedding_dim: int | None = None,
    ) -> None:
        """Apply idempotent schema migration with validated parameterized vector dimension."""
        dim = (
            self._embedding_dim if embedding_dim is None else _validate_positive_dim(embedding_dim)
        )
        raw_sql = migration_path.read_text(encoding="utf-8")
        if _EMBEDDING_PLACEHOLDER not in raw_sql:
            raise ValueError(
                f"Migration {migration_path} is missing {_EMBEDDING_PLACEHOLDER} placeholder."
            )
        migration_sql = raw_sql.replace(_EMBEDDING_PLACEHOLDER, str(dim))

        async with self._connection(register_vector=False) as conn:
            async with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT to_regclass('schema_meta') AS reg")
                reg_row = await cur.fetchone()
                if reg_row is not None and reg_row["reg"] is not None:
                    await cur.execute("SELECT value FROM schema_meta WHERE key = 'embedding_dim'")
                    meta_row = await cur.fetchone()
                    if meta_row is not None:
                        actual_dim = int(meta_row["value"])
                        if actual_dim != dim:
                            raise SchemaDimensionMismatchError(
                                expected_dim=dim,
                                actual_dim=actual_dim,
                            )

                await cur.execute(migration_sql)
                await cur.execute(
                    """
                        INSERT INTO schema_meta (key, value)
                        VALUES ('embedding_dim', %s)
                        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                        """,
                    (str(dim),),
                )

            await self._register_vector_on_conn(conn)
            self._embedding_dim = dim

    async def create_session(
        self,
        task: TaskSpec,
        caps: SessionCaps,
        *,
        mode: EconomicMode = EconomicMode.METERED_API,
        rubric_criteria: tuple[RubricCriterion, ...] = (),
        difficulty: DifficultyTier | None = None,
    ) -> SessionRecord:
        session_id = uuid4()
        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                f"""
                    INSERT INTO sessions (
                        session_id,
                        task_id,
                        domain,
                        task_spec_json,
                        rubric_json,
                        mode,
                        difficulty_tier,
                        status,
                        max_usd_budget,
                        max_total_tokens,
                        max_wall_clock_minutes,
                        max_iterations,
                        stagnation_window_k
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING {_SESSION_COLUMNS}
                    """,
                (
                    session_id,
                    task.task_id,
                    task.domain,
                    Jsonb(_task_to_dict(task)),
                    Jsonb([_rubric_to_dict(item) for item in rubric_criteria]),
                    mode.value,
                    difficulty.value if difficulty is not None else None,
                    SessionStatus.RUNNING.value,
                    caps.max_usd_budget,
                    caps.max_total_tokens,
                    caps.max_wall_clock_minutes,
                    caps.max_iterations,
                    caps.stagnation_window_k,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_session(row)

    async def get_session(self, session_id: UUID) -> SessionRecord | None:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE session_id = %s",
                (session_id,),
            )
            row = await cur.fetchone()
            return _row_to_session(row) if row is not None else None

    async def update_session_status(
        self,
        session_id: UUID,
        status: SessionStatus,
        *,
        stop_reason: str | None = None,
        best_node_id: UUID | None = None,
    ) -> SessionRecord:
        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            if best_node_id is not None:
                await cur.execute(
                    "SELECT 1 FROM sessions WHERE session_id = %s",
                    (session_id,),
                )
                if await cur.fetchone() is None:
                    raise SessionNotFoundError(str(session_id))
                await cur.execute(
                    "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                    (best_node_id, session_id),
                )
                if await cur.fetchone() is None:
                    raise NodeNotFoundError(str(best_node_id))
            await cur.execute(
                f"""
                    UPDATE sessions
                    SET
                        status = %s,
                        stop_reason = %s,
                        best_node_id = COALESCE(%s, best_node_id),
                        updated_at = NOW()
                    WHERE session_id = %s
                    RETURNING {_SESSION_COLUMNS}
                    """,
                (status.value, stop_reason, best_node_id, session_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise SessionNotFoundError(str(session_id))
            return _row_to_session(row)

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
        if add_usd < 0 or add_tokens < 0 or add_minutes < 0 or add_iterations < 0:
            raise ValueError("Budget extension deltas must be non-negative.")

        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                f"""
                    UPDATE sessions
                    SET
                        max_usd_budget = max_usd_budget + %s,
                        max_total_tokens = max_total_tokens + %s,
                        max_wall_clock_minutes = max_wall_clock_minutes + %s,
                        max_iterations = max_iterations + %s,
                        pause_requested = CASE
                            WHEN %s THEN FALSE
                            ELSE pause_requested
                        END,
                        updated_at = NOW()
                    WHERE session_id = %s
                    RETURNING {_SESSION_COLUMNS}
                    """,
                (
                    add_usd,
                    add_tokens,
                    add_minutes,
                    add_iterations,
                    clear_pause_requested,
                    session_id,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                raise SessionNotFoundError(str(session_id))
            return _row_to_session(row)

    async def set_pause_requested(self, session_id: UUID, requested: bool) -> None:
        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                """
                    UPDATE sessions
                    SET pause_requested = %s, updated_at = NOW()
                    WHERE session_id = %s
                    RETURNING session_id
                    """,
                (requested, session_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise SessionNotFoundError(str(session_id))

    async def is_pause_requested(self, session_id: UUID) -> bool:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT pause_requested FROM sessions WHERE session_id = %s",
                (session_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise SessionNotFoundError(str(session_id))
            return bool(row["pause_requested"])

    async def _insert_node_on_conn(
        self,
        conn: AsyncConnection[Any],
        node: SearchNode,
        *,
        on_conflict_ignore: bool = False,
    ) -> None:
        conflict_clause = "ON CONFLICT (node_id) DO NOTHING" if on_conflict_ignore else ""
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                INSERT INTO search_nodes (
                    node_id,
                    session_id,
                    parent_id,
                    depth,
                    state_ref,
                    state_meta_json,
                    hypothesis,
                    strategy_tag,
                    action_origin,
                    status,
                    visit_count,
                    stagnation_count,
                    distilled_summary,
                    diff_stat_json,
                    grounding_json,
                    critic_score,
                    tokens_spent,
                    created_at
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                {conflict_clause}
                """,
                (
                    node.node_id,
                    node.session_id,
                    node.parent_id,
                    node.depth,
                    node.state_ref.ref_id,
                    Jsonb(dict(node.state_ref.metadata)),
                    node.hypothesis,
                    node.strategy_tag,
                    node.action_origin.value,
                    node.status.value,
                    node.visit_count,
                    node.stagnation_count,
                    node.distilled_summary,
                    Jsonb(_diff_stat_to_dict(node.diff_stat)),
                    (
                        Jsonb(_grounding_to_dict(node.grounding))
                        if node.grounding is not None
                        else None
                    ),
                    node.critic_score,
                    node.tokens_spent,
                    node.created_at,
                ),
            )
            await cur.execute(
                """
                INSERT INTO node_posteriors (node_id)
                VALUES (%s)
                ON CONFLICT (node_id) DO NOTHING
                """,
                (node.node_id,),
            )

    async def add_node(self, node: SearchNode) -> SearchNode:
        async with self._connection() as conn, conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT 1 FROM sessions WHERE session_id = %s",
                    (node.session_id,),
                )
                if await cur.fetchone() is None:
                    raise SessionNotFoundError(str(node.session_id))
                if node.parent_id is not None:
                    await cur.execute(
                        "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                        (node.parent_id, node.session_id),
                    )
                    if await cur.fetchone() is None:
                        raise NodeNotFoundError(str(node.parent_id))

            await self._insert_node_on_conn(conn, node, on_conflict_ignore=False)

            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"""
                        SELECT {_NODE_COLUMNS}
                        FROM search_nodes n
                        JOIN sessions s ON s.session_id = n.session_id
                        WHERE n.node_id = %s
                        """,
                    (node.node_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                return _row_to_node(row)

    async def get_node(self, node_id: UUID) -> SearchNode | None:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                    SELECT {_NODE_COLUMNS}
                    FROM search_nodes n
                    JOIN sessions s ON s.session_id = n.session_id
                    WHERE n.node_id = %s
                    """,
                (node_id,),
            )
            row = await cur.fetchone()
            return _row_to_node(row) if row is not None else None

    async def list_children(self, parent_id: UUID) -> list[SearchNode]:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                    SELECT {_NODE_COLUMNS}
                    FROM search_nodes n
                    JOIN sessions s ON s.session_id = n.session_id
                    WHERE n.parent_id = %s
                    ORDER BY n.created_at ASC, n.node_id ASC
                    """,
                (parent_id,),
            )
            rows = await cur.fetchall()
            return [_row_to_node(row) for row in rows]

    async def list_session_nodes(self, session_id: UUID) -> list[SearchNode]:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                    SELECT {_NODE_COLUMNS}
                    FROM search_nodes n
                    JOIN sessions s ON s.session_id = n.session_id
                    WHERE n.session_id = %s
                    ORDER BY n.depth ASC, n.created_at ASC, n.node_id ASC
                    """,
                (session_id,),
            )
            rows = await cur.fetchall()
            return [_row_to_node(row) for row in rows]

    async def prune_subtree(self, node_id: UUID) -> list[UUID]:
        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                """
                    WITH RECURSIVE subtree AS (
                        SELECT node_id
                        FROM search_nodes
                        WHERE node_id = %s
                        UNION ALL
                        SELECT child.node_id
                        FROM search_nodes child
                        JOIN subtree parent ON child.parent_id = parent.node_id
                    )
                    UPDATE search_nodes
                    SET status = %s
                    FROM subtree
                    WHERE search_nodes.node_id = subtree.node_id
                    RETURNING search_nodes.node_id
                    """,
                (node_id, NodeStatus.PRUNED.value),
            )
            rows = await cur.fetchall()
            if not rows:
                raise NodeNotFoundError(str(node_id))
            return [row["node_id"] for row in rows]

    async def _update_posterior_on_conn(
        self,
        conn: AsyncConnection[Any],
        node_id: UUID,
        action: Literal["gen", "cont"],
        reward: float,
        *,
        session_id: UUID | None = None,
    ) -> NodePosterior:
        clamped = min(max(float(reward), 0.0), 1.0)
        alpha_delta = clamped
        beta_delta = 1.0 - clamped
        session_clause = (
            " AND EXISTS ("
            "SELECT 1 FROM search_nodes sn "
            "WHERE sn.node_id = node_posteriors.node_id AND sn.session_id = %s"
            ")"
            if session_id is not None
            else ""
        )
        if action == "gen":
            sql = f"""
                UPDATE node_posteriors
                SET
                    gen_alpha = gen_alpha + %s,
                    gen_beta = gen_beta + %s,
                    gen_pulls = gen_pulls + 1,
                    updated_at = NOW()
                WHERE node_id = %s{session_clause}
                RETURNING {_POSTERIOR_COLUMNS}
            """
        elif action == "cont":
            sql = f"""
                UPDATE node_posteriors
                SET
                    cont_alpha = cont_alpha + %s,
                    cont_beta = cont_beta + %s,
                    cont_pulls = cont_pulls + 1,
                    updated_at = NOW()
                WHERE node_id = %s{session_clause}
                RETURNING {_POSTERIOR_COLUMNS}
            """
        else:
            raise ValueError(f"Unsupported posterior action: {action!r}")

        params: tuple[Any, ...] = (
            (alpha_delta, beta_delta, node_id, session_id)
            if session_id is not None
            else (alpha_delta, beta_delta, node_id)
        )
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            row = await cur.fetchone()
            if row is None:
                raise NodeNotFoundError(str(node_id))
            return _row_to_posterior(row)

    async def get_posterior(self, node_id: UUID) -> NodePosterior:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT {_POSTERIOR_COLUMNS} FROM node_posteriors WHERE node_id = %s",
                (node_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise NodeNotFoundError(str(node_id))
            return _row_to_posterior(row)

    async def update_gen_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        async with self._connection() as conn, conn.transaction():
            return await self._update_posterior_on_conn(conn, node_id, "gen", reward)

    async def update_cont_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        async with self._connection() as conn, conn.transaction():
            return await self._update_posterior_on_conn(conn, node_id, "cont", reward)

    async def _insert_usage_on_conn(
        self,
        conn: AsyncConnection[Any],
        session_id: UUID,
        usage: UsageRecord,
    ) -> None:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                INSERT INTO cost_ledger (
                    session_id,
                    node_id,
                    role_slot,
                    role,
                    provider,
                    model,
                    effort_level,
                    input_tokens,
                    output_tokens,
                    thought_tokens,
                    cached_tokens,
                    total_tokens,
                    usd_cost,
                    latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    session_id,
                    usage.node_id,
                    usage.role_slot.value,
                    usage.role.value,
                    usage.provider,
                    usage.model,
                    usage.effort_level.value if usage.effort_level is not None else None,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.thought_tokens,
                    usage.cached_tokens,
                    usage.total_tokens,
                    usage.usd_cost,
                    usage.latency_ms,
                ),
            )

    async def _append_event_on_conn(
        self,
        conn: AsyncConnection[Any],
        event: SessionEvent,
    ) -> SessionEvent:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                INSERT INTO session_events (
                    session_id,
                    node_id,
                    event_type,
                    payload_json,
                    created_at
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING seq_id, session_id, node_id, event_type, payload_json, created_at
                """,
                (
                    event.session_id,
                    event.node_id,
                    event.event_type,
                    Jsonb(dict(event.payload)),
                    event.timestamp,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return SessionEvent(
                seq_id=int(row["seq_id"]),
                session_id=row["session_id"],
                node_id=row["node_id"],
                event_type=str(row["event_type"]),
                payload=dict(row["payload_json"] or {}),
                timestamp=row["created_at"],
            )

    async def _upsert_lesson_on_conn(
        self,
        conn: AsyncConnection[Any],
        lesson: FailureLesson,
    ) -> FailureLesson:
        vector = self._validate_embedding(lesson.embedding)
        unique_node_ids = list(dict.fromkeys(lesson.node_ids))
        async with conn.cursor(row_factory=dict_row) as cur:
            if unique_node_ids:
                await cur.execute(
                    """
                    SELECT node_id
                    FROM search_nodes
                    WHERE node_id = ANY(%s) AND session_id <> %s
                    LIMIT 1
                    """,
                    (unique_node_ids, lesson.session_id),
                )
                foreign_row = await cur.fetchone()
                if foreign_row is not None:
                    raise NodeNotFoundError(str(foreign_row["node_id"]))
            await cur.execute(
                f"""
                INSERT INTO failure_lessons (
                    lesson_id,
                    session_id,
                    domain,
                    hypothesis,
                    error_signature,
                    root_cause_lesson,
                    embedding_model,
                    embedding,
                    occurrence_count,
                    node_ids,
                    created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (session_id, error_signature) DO UPDATE SET
                    hypothesis = EXCLUDED.hypothesis,
                    root_cause_lesson = EXCLUDED.root_cause_lesson,
                    embedding_model = EXCLUDED.embedding_model,
                    embedding = EXCLUDED.embedding,
                    occurrence_count =
                        failure_lessons.occurrence_count + EXCLUDED.occurrence_count,
                    node_ids = ARRAY(
                        SELECT elem
                        FROM unnest(failure_lessons.node_ids || EXCLUDED.node_ids)
                            WITH ORDINALITY AS t(elem, ord)
                        GROUP BY elem
                        ORDER BY MIN(ord)
                    )
                RETURNING {_LESSON_COLUMNS}
                """,
                (
                    lesson.lesson_id,
                    lesson.session_id,
                    lesson.domain,
                    lesson.hypothesis,
                    lesson.error_signature,
                    lesson.root_cause_lesson,
                    lesson.embedding_model,
                    vector,
                    lesson.occurrence_count,
                    unique_node_ids,
                    lesson.created_at,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_lesson(row)

    async def checkpoint_step(self, checkpoint: StepCheckpoint) -> SessionRecord:
        async with self._connection() as conn, conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT 1 FROM sessions WHERE session_id = %s FOR UPDATE",
                    (checkpoint.session_id,),
                )
                if await cur.fetchone() is None:
                    raise SessionNotFoundError(str(checkpoint.session_id))

            if checkpoint.node is not None:
                if checkpoint.node.session_id != checkpoint.session_id:
                    raise ValueError("checkpoint.node.session_id must match checkpoint.session_id.")
                if checkpoint.node.node_id != checkpoint.node_id:
                    raise ValueError("checkpoint.node.node_id must match checkpoint.node_id.")
                if checkpoint.node.parent_id is not None:
                    async with conn.cursor(row_factory=dict_row) as cur:
                        await cur.execute(
                            "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                            (checkpoint.node.parent_id, checkpoint.session_id),
                        )
                        if await cur.fetchone() is None:
                            raise NodeNotFoundError(str(checkpoint.node.parent_id))
                await self._insert_node_on_conn(conn, checkpoint.node, on_conflict_ignore=True)

            node_tokens_delta = sum(
                usage.total_tokens
                for usage in checkpoint.usage_records
                if usage.node_id is None or usage.node_id == checkpoint.node_id
            )

            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                        UPDATE search_nodes
                        SET
                            status = COALESCE(%s, status),
                            grounding_json = COALESCE(%s, grounding_json),
                            critic_score = COALESCE(%s, critic_score),
                            distilled_summary = COALESCE(%s, distilled_summary),
                            stagnation_count = COALESCE(%s, stagnation_count),
                            visit_count = visit_count + %s,
                            tokens_spent = tokens_spent + %s
                        WHERE node_id = %s AND session_id = %s
                        RETURNING node_id
                        """,
                    (
                        checkpoint.status.value if checkpoint.status is not None else None,
                        (
                            Jsonb(_grounding_to_dict(checkpoint.grounding))
                            if checkpoint.grounding is not None
                            else None
                        ),
                        checkpoint.critic_score,
                        checkpoint.distilled_summary,
                        checkpoint.stagnation_count,
                        checkpoint.visit_count_delta,
                        node_tokens_delta,
                        checkpoint.node_id,
                        checkpoint.session_id,
                    ),
                )
                if await cur.fetchone() is None:
                    raise NodeNotFoundError(str(checkpoint.node_id))

            if checkpoint.posterior_target_node_id is not None:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                        (checkpoint.posterior_target_node_id, checkpoint.session_id),
                    )
                    if await cur.fetchone() is None:
                        raise NodeNotFoundError(str(checkpoint.posterior_target_node_id))

            if checkpoint.posterior_action is not None and checkpoint.posterior_reward is not None:
                target_node_id = checkpoint.posterior_target_node_id or checkpoint.node_id
                await self._update_posterior_on_conn(
                    conn,
                    target_node_id,
                    checkpoint.posterior_action,
                    checkpoint.posterior_reward,
                    session_id=checkpoint.session_id,
                )

            for usage in checkpoint.usage_records:
                if usage.node_id is not None:
                    async with conn.cursor(row_factory=dict_row) as cur:
                        await cur.execute(
                            "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                            (usage.node_id, checkpoint.session_id),
                        )
                        if await cur.fetchone() is None:
                            raise NodeNotFoundError(str(usage.node_id))
                await self._insert_usage_on_conn(conn, checkpoint.session_id, usage)

            for lesson in checkpoint.failure_lessons:
                if lesson.session_id != checkpoint.session_id:
                    raise ValueError(
                        "checkpoint failure_lesson.session_id must match checkpoint.session_id."
                    )
                await self._upsert_lesson_on_conn(conn, lesson)

            for event in checkpoint.events:
                if event.session_id != checkpoint.session_id:
                    raise ValueError(
                        "checkpoint event.session_id must match checkpoint.session_id."
                    )
                if event.node_id is not None:
                    async with conn.cursor(row_factory=dict_row) as cur:
                        await cur.execute(
                            "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                            (event.node_id, checkpoint.session_id),
                        )
                        if await cur.fetchone() is None:
                            raise NodeNotFoundError(str(event.node_id))
                await self._append_event_on_conn(conn, event)

            if checkpoint.best_node_id is not None:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                        (checkpoint.best_node_id, checkpoint.session_id),
                    )
                    if await cur.fetchone() is None:
                        raise NodeNotFoundError(str(checkpoint.best_node_id))

            total_tokens_delta = sum(usage.total_tokens for usage in checkpoint.usage_records)
            thought_tokens_delta = sum(usage.thought_tokens for usage in checkpoint.usage_records)
            usd_delta = sum(usage.usd_cost for usage in checkpoint.usage_records)
            iterations_delta = 1 if checkpoint.increment_iteration else 0

            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"""
                        UPDATE sessions
                        SET
                            spent_tokens = spent_tokens + %s,
                            spent_thought_tokens = spent_thought_tokens + %s,
                            spent_usd = spent_usd + %s,
                            active_compute_seconds = active_compute_seconds + %s,
                            iterations_completed = iterations_completed + %s,
                            best_node_id = COALESCE(%s, best_node_id),
                            updated_at = NOW()
                        WHERE session_id = %s
                        RETURNING {_SESSION_COLUMNS}
                        """,
                    (
                        total_tokens_delta,
                        thought_tokens_delta,
                        usd_delta,
                        checkpoint.active_compute_seconds_delta,
                        iterations_delta,
                        checkpoint.best_node_id,
                        checkpoint.session_id,
                    ),
                )
                session_row = await cur.fetchone()
                assert session_row is not None
                return _row_to_session(session_row)

    async def add_hint(
        self,
        session_id: UUID,
        guidance: str,
        *,
        node_id: UUID | None = None,
    ) -> SessionHint:
        hint_id = uuid4()
        async with (
            self._connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                "SELECT 1 FROM sessions WHERE session_id = %s",
                (session_id,),
            )
            if await cur.fetchone() is None:
                raise SessionNotFoundError(str(session_id))
            if node_id is not None:
                await cur.execute(
                    "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                    (node_id, session_id),
                )
                if await cur.fetchone() is None:
                    raise NodeNotFoundError(str(node_id))

            await cur.execute(
                """
                    INSERT INTO session_hints (hint_id, session_id, node_id, guidance)
                    VALUES (%s, %s, %s, %s)
                    RETURNING hint_id, session_id, node_id, guidance, created_at
                    """,
                (hint_id, session_id, node_id, guidance),
            )
            row = await cur.fetchone()
            assert row is not None
            return SessionHint(
                hint_id=row["hint_id"],
                session_id=row["session_id"],
                node_id=row["node_id"],
                guidance=str(row["guidance"]),
                created_at=row["created_at"],
            )

    async def list_hints(
        self,
        session_id: UUID,
        *,
        node_id: UUID | None = None,
    ) -> list[SessionHint]:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            if node_id is None:
                await cur.execute(
                    """
                        SELECT hint_id, session_id, node_id, guidance, created_at
                        FROM session_hints
                        WHERE session_id = %s
                        ORDER BY created_at ASC, hint_id ASC
                        """,
                    (session_id,),
                )
            else:
                await cur.execute(
                    """
                        SELECT hint_id, session_id, node_id, guidance, created_at
                        FROM session_hints
                        WHERE session_id = %s AND node_id = %s
                        ORDER BY created_at ASC, hint_id ASC
                        """,
                    (session_id, node_id),
                )
            rows = await cur.fetchall()
            return [
                SessionHint(
                    hint_id=row["hint_id"],
                    session_id=row["session_id"],
                    node_id=row["node_id"],
                    guidance=str(row["guidance"]),
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    async def record_usage(self, session_id: UUID, usage: UsageRecord) -> None:
        async with self._connection() as conn, conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                        UPDATE sessions
                        SET
                            spent_tokens = spent_tokens + %s,
                            spent_thought_tokens = spent_thought_tokens + %s,
                            spent_usd = spent_usd + %s,
                            updated_at = NOW()
                        WHERE session_id = %s
                        RETURNING session_id
                        """,
                    (usage.total_tokens, usage.thought_tokens, usage.usd_cost, session_id),
                )
                if await cur.fetchone() is None:
                    raise SessionNotFoundError(str(session_id))
                if usage.node_id is not None:
                    await cur.execute(
                        "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                        (usage.node_id, session_id),
                    )
                    if await cur.fetchone() is None:
                        raise NodeNotFoundError(str(usage.node_id))
            await self._insert_usage_on_conn(conn, session_id, usage)

    async def list_usage(self, session_id: UUID) -> list[UsageRecord]:
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                    SELECT
                        node_id,
                        role_slot,
                        role,
                        provider,
                        model,
                        effort_level,
                        input_tokens,
                        output_tokens,
                        thought_tokens,
                        cached_tokens,
                        usd_cost,
                        latency_ms
                    FROM cost_ledger
                    WHERE session_id = %s
                    ORDER BY created_at ASC, entry_id ASC
                    """,
                (session_id,),
            )
            rows = await cur.fetchall()
            return [
                UsageRecord(
                    node_id=row["node_id"],
                    role_slot=RoleSlot(str(row["role_slot"])),
                    role=Role(str(row["role"])),
                    provider=str(row["provider"]),
                    model=str(row["model"]),
                    effort_level=(
                        EffortLevel(str(row["effort_level"]))
                        if row["effort_level"] is not None
                        else None
                    ),
                    input_tokens=int(row["input_tokens"]),
                    output_tokens=int(row["output_tokens"]),
                    thought_tokens=int(row["thought_tokens"]),
                    cached_tokens=int(row["cached_tokens"]),
                    usd_cost=float(row["usd_cost"]),
                    latency_ms=int(row["latency_ms"]),
                )
                for row in rows
            ]

    async def append_event(self, event: SessionEvent) -> SessionEvent:
        async with self._connection() as conn, conn.transaction():
            if event.node_id is not None:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        "SELECT 1 FROM search_nodes WHERE node_id = %s AND session_id = %s",
                        (event.node_id, event.session_id),
                    )
                    if await cur.fetchone() is None:
                        await cur.execute(
                            "SELECT 1 FROM sessions WHERE session_id = %s",
                            (event.session_id,),
                        )
                        if await cur.fetchone() is None:
                            raise SessionNotFoundError(str(event.session_id))
                        raise NodeNotFoundError(str(event.node_id))
            try:
                return await self._append_event_on_conn(conn, event)
            except pg_errors.ForeignKeyViolation as exc:
                constraint = getattr(exc.diag, "constraint_name", None)
                if constraint == "session_events_node_id_fkey" or (
                    constraint is not None and "node_id" in constraint
                ):
                    raise NodeNotFoundError(str(event.node_id)) from exc
                raise SessionNotFoundError(str(event.session_id)) from exc

    async def list_events(
        self,
        session_id: UUID,
        *,
        after_seq_id: int = 0,
        limit: int = 100,
    ) -> list[SessionEvent]:
        if limit <= 0:
            return []
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                    SELECT seq_id, session_id, node_id, event_type, payload_json, created_at
                    FROM session_events
                    WHERE session_id = %s AND seq_id > %s
                    ORDER BY seq_id ASC
                    LIMIT %s
                    """,
                (session_id, after_seq_id, limit),
            )
            rows = await cur.fetchall()
            return [
                SessionEvent(
                    seq_id=int(row["seq_id"]),
                    session_id=row["session_id"],
                    node_id=row["node_id"],
                    event_type=str(row["event_type"]),
                    payload=dict(row["payload_json"] or {}),
                    timestamp=row["created_at"],
                )
                for row in rows
            ]

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson:
        self._validate_embedding(lesson.embedding)
        async with self._connection() as conn, conn.transaction():
            try:
                return await self._upsert_lesson_on_conn(conn, lesson)
            except pg_errors.ForeignKeyViolation as exc:
                raise SessionNotFoundError(str(lesson.session_id)) from exc

    async def query_similar(
        self,
        session_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLessonMatch]:
        vector = self._validate_embedding(query_embedding)
        if top_k <= 0:
            return []
        async with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                    SELECT
                        {_LESSON_COLUMNS},
                        (embedding <=> %s) AS cosine_distance
                    FROM failure_lessons
                    WHERE session_id = %s AND domain = %s
                    ORDER BY embedding <=> %s ASC, created_at ASC
                    LIMIT %s
                    """,
                (vector, session_id, domain, vector, top_k),
            )
            rows = await cur.fetchall()
            return [
                FailureLessonMatch(
                    lesson=_row_to_lesson(row),
                    cosine_distance=float(row["cosine_distance"]),
                )
                for row in rows
            ]
