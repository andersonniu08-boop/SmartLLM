"""Blind Gate 1 tests for Slice 1: Postgres 17 + pgvector persistence."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio

from smartllm.memory.models import (
    NodeNotFoundError,
    SchemaDimensionMismatchError,
    SessionCaps,
    SessionNotFoundError,
    StepCheckpoint,
)
from smartllm.memory.postgres import PostgresSearchStore
from smartllm.types import (
    ActionOrigin,
    DifficultyTier,
    DiffStat,
    EconomicMode,
    EffortLevel,
    FailureLesson,
    GroundingSignal,
    NodeStatus,
    Role,
    RoleSlot,
    RubricCriterion,
    SearchNode,
    SessionEvent,
    SessionStatus,
    StateRef,
    TaskSpec,
    UsageRecord,
    VerificationStage,
)
from tests.fakes import deterministic_embedding

DEFAULT_DSN = "postgresql://smartllm:smartllm@localhost:5432/smartllm"
TEST_DIM = 16


def _base_dsn() -> str:
    return os.environ.get("SMARTLLM_DATABASE_URL", DEFAULT_DSN)


def _dsn_for_schema(base_dsn: str, schema: str) -> str:
    parsed = urlsplit(base_dsn)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "options"]
    params.append(("options", f"-csearch_path={schema},public"))
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(params), parsed.fragment)
    )


def _make_task(task_id: str = "task-storage-1", domain: str = "code_git") -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        domain=domain,
        prompt="Fix off-by-one bug in parser",
        repo_path="/tmp/fake-repo",
        base_ref="HEAD",
        verify_commands=("pytest -q",),
        protected_paths=("tests/*",),
        rubric_criteria=(
            RubricCriterion(
                criterion_id="c1",
                description="All existing tests pass",
                required=True,
                verification_source="tier0",
            ),
        ),
        metadata={"priority": "high"},
    )


@pytest.fixture(scope="module")
def _asyncio_loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Use SelectorEventLoop on Windows because psycopg 3 async rejects ProactorEventLoop."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop
    return None


@pytest_asyncio.fixture
async def isolated_dsn() -> AsyncIterator[str]:
    """Create an isolated PostgreSQL schema per test and drop it on teardown."""
    base_dsn = _base_dsn()
    schema = f"test_s1_{uuid4().hex[:12]}"
    async with await psycopg.AsyncConnection.connect(base_dsn, autocommit=True) as conn:
        await conn.execute("SET search_path TO public")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        await conn.execute(f'CREATE SCHEMA "{schema}"')
    dsn = _dsn_for_schema(base_dsn, schema)
    try:
        yield dsn
    finally:
        async with await psycopg.AsyncConnection.connect(base_dsn, autocommit=True) as conn:
            await conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest_asyncio.fixture
async def store(isolated_dsn: str) -> AsyncIterator[PostgresSearchStore]:
    """Open and initialize a PostgresSearchStore on the isolated schema."""
    s = PostgresSearchStore(isolated_dsn, embedding_dim=TEST_DIM)
    await s.open()
    await s.init_schema(embedding_dim=TEST_DIM)
    try:
        yield s
    finally:
        await s.close()


async def test_init_schema_idempotent_and_dimension_mismatch(isolated_dsn: str) -> None:
    s1 = PostgresSearchStore(isolated_dsn, embedding_dim=TEST_DIM)
    await s1.open()
    try:
        await s1.init_schema(embedding_dim=TEST_DIM)
        # Second call with identical dimension must be idempotent.
        await s1.init_schema(embedding_dim=TEST_DIM)

        # Invalid non-positive dimensions must raise ValueError.
        with pytest.raises(ValueError):
            await s1.init_schema(embedding_dim=0)
        with pytest.raises(ValueError):
            await s1.init_schema(embedding_dim=-8)

        # Conflicting dimension must raise SchemaDimensionMismatchError without mutating schema.
        with pytest.raises(SchemaDimensionMismatchError) as exc_info:
            await s1.init_schema(embedding_dim=32)
        assert exc_info.value.expected_dim == 32
        assert exc_info.value.actual_dim == TEST_DIM

        # Confirm schema still works with original dimension after failed mismatch.
        await s1.init_schema(embedding_dim=TEST_DIM)
    finally:
        await s1.close()


async def test_session_lifecycle_status_and_budget_extension(store: PostgresSearchStore) -> None:
    task = _make_task()
    caps = SessionCaps(
        max_usd_budget=2.5,
        max_total_tokens=100_000,
        max_wall_clock_minutes=30.0,
        max_iterations=10,
        stagnation_window_k=4,
    )
    created = await store.create_session(
        task,
        caps,
        mode=EconomicMode.METERED_API,
        rubric_criteria=task.rubric_criteria,
        difficulty=DifficultyTier.MEDIUM,
    )
    assert created.status == SessionStatus.RUNNING
    assert created.mode == EconomicMode.METERED_API
    assert created.difficulty_tier == DifficultyTier.MEDIUM
    assert created.pause_requested is False
    assert created.max_usd_budget == pytest.approx(2.5)
    assert created.max_total_tokens == 100_000
    assert created.max_wall_clock_minutes == pytest.approx(30.0)
    assert created.max_iterations == 10
    assert created.stagnation_window_k == 4

    fetched = await store.get_session(created.session_id)
    assert fetched is not None
    assert fetched.session_id == created.session_id
    assert fetched.task_spec.task_id == task.task_id
    assert fetched.task_spec.protected_paths == task.protected_paths
    assert len(fetched.rubric_criteria) == 1

    # Missing session returns None on get_session.
    missing_id = uuid4()
    assert await store.get_session(missing_id) is None

    # Update status and best_node_id.
    root = await store.add_node(
        SearchNode(
            session_id=created.session_id,
            state_ref=StateRef(ref_id="deadbeef", domain="code_git"),
        )
    )
    updated = await store.update_session_status(
        created.session_id,
        SessionStatus.PAUSED_BUDGET,
        stop_reason="usd_budget_exhausted",
        best_node_id=root.node_id,
    )
    assert updated.status == SessionStatus.PAUSED_BUDGET
    assert updated.stop_reason == "usd_budget_exhausted"
    assert updated.best_node_id == root.node_id

    # Missing session raises SessionNotFoundError on mutators.
    with pytest.raises(SessionNotFoundError):
        await store.update_session_status(missing_id, SessionStatus.STOPPED)
    with pytest.raises(SessionNotFoundError):
        await store.extend_session_budget(missing_id, add_usd=1.0)

    # Set pause_requested, then extend budget with clear_pause_requested=False first.
    await store.set_pause_requested(created.session_id, True)
    ext1 = await store.extend_session_budget(
        created.session_id,
        add_usd=1.5,
        add_tokens=50_000,
        add_minutes=15.0,
        add_iterations=5,
        clear_pause_requested=False,
    )
    assert ext1.max_usd_budget == pytest.approx(4.0)
    assert ext1.max_total_tokens == 150_000
    assert ext1.max_wall_clock_minutes == pytest.approx(45.0)
    assert ext1.max_iterations == 15
    assert ext1.pause_requested is True

    # Negative deltas must raise ValueError and leave caps unchanged.
    with pytest.raises(ValueError):
        await store.extend_session_budget(created.session_id, add_usd=-0.01)
    with pytest.raises(ValueError):
        await store.extend_session_budget(created.session_id, add_tokens=-1)
    with pytest.raises(ValueError):
        await store.extend_session_budget(created.session_id, add_minutes=-1.0)
    with pytest.raises(ValueError):
        await store.extend_session_budget(created.session_id, add_iterations=-1)

    after_invalid = await store.get_session(created.session_id)
    assert after_invalid is not None
    assert after_invalid.max_usd_budget == pytest.approx(4.0)
    assert after_invalid.max_total_tokens == 150_000

    # Extend with clear_pause_requested=True clears pause flag.
    ext2 = await store.extend_session_budget(
        created.session_id,
        add_usd=0.5,
        clear_pause_requested=True,
    )
    assert ext2.max_usd_budget == pytest.approx(4.5)
    assert ext2.pause_requested is False


async def test_cross_process_pause_requested_flag(
    isolated_dsn: str,
    store: PostgresSearchStore,
) -> None:
    session = await store.create_session(_make_task(), SessionCaps())
    other_store = PostgresSearchStore(isolated_dsn, embedding_dim=TEST_DIM)
    await other_store.open()
    try:
        assert await other_store.is_pause_requested(session.session_id) is False
        await store.set_pause_requested(session.session_id, True)
        assert await other_store.is_pause_requested(session.session_id) is True

        await other_store.set_pause_requested(session.session_id, False)
        assert await store.is_pause_requested(session.session_id) is False

        missing_id = uuid4()
        with pytest.raises(SessionNotFoundError):
            await other_store.set_pause_requested(missing_id, True)
        with pytest.raises(SessionNotFoundError):
            await other_store.is_pause_requested(missing_id)
    finally:
        await other_store.close()


async def test_search_tree_nodes_and_recursive_subtree_pruning(
    store: PostgresSearchStore,
) -> None:
    session = await store.create_session(_make_task(), SessionCaps())
    sid = session.session_id

    root = await store.add_node(
        SearchNode(session_id=sid, state_ref=StateRef(ref_id="sha-root", domain="code_git"))
    )
    branch_a = await store.add_node(
        SearchNode(
            session_id=sid,
            parent_id=root.node_id,
            depth=1,
            state_ref=StateRef(ref_id="sha-a", domain="code_git"),
            action_origin=ActionOrigin.GEN,
        )
    )
    child_a1 = await store.add_node(
        SearchNode(
            session_id=sid,
            parent_id=branch_a.node_id,
            depth=2,
            state_ref=StateRef(ref_id="sha-a1", domain="code_git"),
            action_origin=ActionOrigin.CONT,
        )
    )
    grandchild_a1 = await store.add_node(
        SearchNode(
            session_id=sid,
            parent_id=child_a1.node_id,
            depth=3,
            state_ref=StateRef(ref_id="sha-a1i", domain="code_git"),
            action_origin=ActionOrigin.CONT,
        )
    )
    branch_b = await store.add_node(
        SearchNode(
            session_id=sid,
            parent_id=root.node_id,
            depth=1,
            state_ref=StateRef(ref_id="sha-b", domain="code_git"),
            action_origin=ActionOrigin.GEN,
        )
    )
    child_b1 = await store.add_node(
        SearchNode(
            session_id=sid,
            parent_id=branch_b.node_id,
            depth=2,
            state_ref=StateRef(ref_id="sha-b1", domain="code_git"),
            action_origin=ActionOrigin.CONT,
        )
    )

    assert await store.get_node(uuid4()) is None
    root_children = await store.list_children(root.node_id)
    assert {n.node_id for n in root_children} == {branch_a.node_id, branch_b.node_id}
    all_nodes = await store.list_session_nodes(sid)
    assert len(all_nodes) == 6

    # Verify default posteriors were initialized atomically on add_node.
    root_post = await store.get_posterior(root.node_id)
    assert (root_post.gen_alpha, root_post.gen_beta, root_post.gen_pulls) == (1.0, 1.0, 0)
    assert (root_post.cont_alpha, root_post.cont_beta, root_post.cont_pulls) == (1.0, 1.0, 0)

    # Prune branch_a recursively; sibling branch_b and root must stay OPEN.
    pruned_ids = await store.prune_subtree(branch_a.node_id)
    assert set(pruned_ids) == {branch_a.node_id, child_a1.node_id, grandchild_a1.node_id}

    for nid in (branch_a.node_id, child_a1.node_id, grandchild_a1.node_id):
        node = await store.get_node(nid)
        assert node is not None
        assert node.status == NodeStatus.PRUNED

    for nid in (root.node_id, branch_b.node_id, child_b1.node_id):
        node = await store.get_node(nid)
        assert node is not None
        assert node.status == NodeStatus.OPEN

    with pytest.raises(NodeNotFoundError):
        await store.prune_subtree(uuid4())


async def test_separated_gen_cont_posteriors_and_clamping(store: PostgresSearchStore) -> None:
    session = await store.create_session(_make_task(), SessionCaps())
    node = await store.add_node(
        SearchNode(
            session_id=session.session_id,
            state_ref=StateRef(ref_id="sha-post", domain="code_git"),
        )
    )

    # Update GEN only; CONT must remain untouched.
    p1 = await store.update_gen_posterior(node.node_id, 0.75)
    assert p1.gen_alpha == pytest.approx(1.75)
    assert p1.gen_beta == pytest.approx(1.25)
    assert p1.gen_pulls == 1
    assert (p1.cont_alpha, p1.cont_beta, p1.cont_pulls) == (1.0, 1.0, 0)

    # Update CONT only; GEN must remain untouched.
    p2 = await store.update_cont_posterior(node.node_id, 0.25)
    assert p2.gen_alpha == pytest.approx(1.75)
    assert p2.gen_beta == pytest.approx(1.25)
    assert p2.gen_pulls == 1
    assert p2.cont_alpha == pytest.approx(1.25)
    assert p2.cont_beta == pytest.approx(1.75)
    assert p2.cont_pulls == 1

    # Clamping outside [0.0, 1.0].
    p3 = await store.update_gen_posterior(node.node_id, 5.0)
    assert p3.gen_alpha == pytest.approx(2.75)
    assert p3.gen_beta == pytest.approx(1.25)
    assert p3.gen_pulls == 2

    p4 = await store.update_cont_posterior(node.node_id, -2.5)
    assert p4.cont_alpha == pytest.approx(1.25)
    assert p4.cont_beta == pytest.approx(2.75)
    assert p4.cont_pulls == 2

    missing_id = uuid4()
    with pytest.raises(NodeNotFoundError):
        await store.get_posterior(missing_id)
    with pytest.raises(NodeNotFoundError):
        await store.update_gen_posterior(missing_id, 0.5)
    with pytest.raises(NodeNotFoundError):
        await store.update_cont_posterior(missing_id, 0.5)


async def test_checkpoint_step_atomic_commit_and_full_rollback(
    store: PostgresSearchStore,
) -> None:
    session = await store.create_session(_make_task(), SessionCaps())
    sid = session.session_id
    root = await store.add_node(
        SearchNode(session_id=sid, state_ref=StateRef(ref_id="sha-root", domain="code_git"))
    )

    child = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        depth=1,
        state_ref=StateRef(ref_id="sha-child-1", domain="code_git"),
        hypothesis="Use binary search boundary check",
        strategy_tag="minimal_fix",
        action_origin=ActionOrigin.GEN,
        diff_stat=DiffStat(files_changed=1, insertions=4, deletions=2, changed_paths=("app.py",)),
    )
    grounding = GroundingSignal(
        passed_all=False,
        stage_reached=VerificationStage.TESTS_FAILED,
        deterministic_score=0.675,
        passed_checks=1,
        total_checks=2,
        error_signature="sig_index_error_01",
        error_excerpt="IndexError: list index out of range",
        diff_lines=6,
    )
    usage1 = UsageRecord(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        provider="mock",
        model="gemini-helium",
        effort_level=EffortLevel.LOW,
        input_tokens=400,
        output_tokens=100,
        thought_tokens=200,
        cached_tokens=150,
        usd_cost=0.0025,
        latency_ms=320,
        node_id=child.node_id,
    )
    lesson = FailureLesson(
        session_id=sid,
        domain="code_git",
        hypothesis=child.hypothesis,
        error_signature="sig_index_error_01",
        root_cause_lesson="Check upper bound before indexing",
        embedding_model="mock-embed-v1",
        embedding=deterministic_embedding("IndexError upper bound check", dim=TEST_DIM),
        node_ids=(child.node_id,),
    )
    event = SessionEvent(
        session_id=sid,
        node_id=child.node_id,
        event_type="step_verified",
        payload={"score": 0.675},
    )

    # Happy-path atomic checkpoint.
    updated_session = await store.checkpoint_step(
        StepCheckpoint(
            session_id=sid,
            node_id=child.node_id,
            node=child,
            status=NodeStatus.VERIFIED,
            grounding=grounding,
            critic_score=0.72,
            distilled_summary="Partial fix passes 1/2 tests",
            stagnation_count=0,
            visit_count_delta=1,
            posterior_action="gen",
            posterior_target_node_id=root.node_id,
            posterior_reward=0.675,
            usage_records=(usage1,),
            failure_lessons=(lesson,),
            events=(event,),
            active_compute_seconds_delta=4.5,
            increment_iteration=True,
            best_node_id=child.node_id,
        )
    )
    assert updated_session.spent_tokens == usage1.total_tokens
    assert updated_session.spent_thought_tokens == 200
    assert updated_session.spent_usd == pytest.approx(0.0025)
    assert updated_session.active_compute_seconds == pytest.approx(4.5)
    assert updated_session.iterations_completed == 1
    assert updated_session.best_node_id == child.node_id

    persisted_child = await store.get_node(child.node_id)
    assert persisted_child is not None
    assert persisted_child.status == NodeStatus.VERIFIED
    assert persisted_child.critic_score == pytest.approx(0.72)
    assert persisted_child.visit_count == 1
    assert persisted_child.tokens_spent == usage1.total_tokens
    assert persisted_child.grounding is not None
    assert persisted_child.grounding.stage_reached == VerificationStage.TESTS_FAILED

    root_post = await store.get_posterior(root.node_id)
    assert root_post.gen_pulls == 1
    assert root_post.gen_alpha == pytest.approx(1.675)
    assert root_post.cont_pulls == 0

    assert len(await store.list_usage(sid)) == 1
    assert len(await store.list_events(sid)) == 1

    # Rollback test 1: invalid posterior_target_node_id mid-transaction.
    failing_child = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        depth=1,
        state_ref=StateRef(ref_id="sha-rollback-1", domain="code_git"),
    )
    bad_checkpoint = StepCheckpoint(
        session_id=sid,
        node_id=failing_child.node_id,
        node=failing_child,
        status=NodeStatus.VERIFIED,
        posterior_action="cont",
        posterior_target_node_id=uuid4(),  # Non-existent node!
        posterior_reward=0.9,
        usage_records=(
            UsageRecord(
                role_slot=RoleSlot.CRITIC_MODEL,
                role=Role.CRITIC,
                provider="mock",
                model="gemini-helium",
                input_tokens=999,
                output_tokens=111,
                thought_tokens=500,
                usd_cost=0.5,
            ),
        ),
        events=(SessionEvent(session_id=sid, event_type="should_rollback"),),
        active_compute_seconds_delta=99.0,
        increment_iteration=True,
    )
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(bad_checkpoint)

    # Verify ZERO partial state leaked from rolled-back transaction.
    assert await store.get_node(failing_child.node_id) is None
    reloaded = await store.get_session(sid)
    assert reloaded is not None
    assert reloaded.spent_tokens == usage1.total_tokens
    assert reloaded.spent_thought_tokens == 200
    assert reloaded.spent_usd == pytest.approx(0.0025)
    assert reloaded.active_compute_seconds == pytest.approx(4.5)
    assert reloaded.iterations_completed == 1
    assert len(await store.list_usage(sid)) == 1
    assert len(await store.list_events(sid)) == 1

    # Rollback test 2: wrong embedding vector length inside failure_lessons.
    failing_child_2 = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        depth=1,
        state_ref=StateRef(ref_id="sha-rollback-2", domain="code_git"),
    )
    bad_lesson = FailureLesson(
        session_id=sid,
        domain="code_git",
        hypothesis="bad dim",
        error_signature="sig_bad_dim",
        root_cause_lesson="wrong dim",
        embedding_model="mock-embed-v1",
        embedding=(0.1, 0.2, 0.3),  # length 3 != TEST_DIM (16)
    )
    with pytest.raises(ValueError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=sid,
                node_id=failing_child_2.node_id,
                node=failing_child_2,
                usage_records=(usage1,),
                failure_lessons=(bad_lesson,),
                increment_iteration=True,
            )
        )
    assert await store.get_node(failing_child_2.node_id) is None
    reloaded2 = await store.get_session(sid)
    assert reloaded2 is not None
    assert reloaded2.iterations_completed == 1
    assert len(await store.list_usage(sid)) == 1

    # Missing session_id raises SessionNotFoundError.
    with pytest.raises(SessionNotFoundError):
        await store.checkpoint_step(StepCheckpoint(session_id=uuid4(), node_id=root.node_id))

    # Missing node_id when node=None raises NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(StepCheckpoint(session_id=sid, node_id=uuid4()))


async def test_hints_usage_and_events_pagination(store: PostgresSearchStore) -> None:
    session = await store.create_session(_make_task(), SessionCaps())
    sid = session.session_id
    node = await store.add_node(
        SearchNode(session_id=sid, state_ref=StateRef(ref_id="sha-h", domain="code_git"))
    )

    h_global = await store.add_hint(sid, "Focus on boundary conditions")
    h_node = await store.add_hint(sid, "Avoid mutating input list", node_id=node.node_id)
    all_hints = await store.list_hints(sid)
    assert {h.hint_id for h in all_hints} == {h_global.hint_id, h_node.hint_id}
    node_hints = await store.list_hints(sid, node_id=node.node_id)
    assert any(h.hint_id == h_node.hint_id for h in node_hints)

    u = UsageRecord(
        role_slot=RoleSlot.PROBE_MODEL,
        role=Role.PROBE_SYNTHESIZER,
        provider="google_genai",
        model="gemini-helium",
        effort_level=EffortLevel.HIGH,
        input_tokens=100,
        output_tokens=50,
        thought_tokens=300,
        cached_tokens=40,
        usd_cost=0.001,
        latency_ms=420,
        node_id=node.node_id,
    )
    await store.record_usage(sid, u)
    usages = await store.list_usage(sid)
    assert len(usages) == 1
    assert usages[0].thought_tokens == 300
    assert usages[0].cached_tokens == 40
    assert usages[0].effort_level == EffortLevel.HIGH

    e1 = await store.append_event(SessionEvent(session_id=sid, event_type="e1", payload={"i": 1}))
    e2 = await store.append_event(SessionEvent(session_id=sid, event_type="e2", payload={"i": 2}))
    e3 = await store.append_event(SessionEvent(session_id=sid, event_type="e3", payload={"i": 3}))
    assert e1.seq_id is not None and e2.seq_id is not None and e3.seq_id is not None
    assert e1.seq_id < e2.seq_id < e3.seq_id

    page = await store.list_events(sid, after_seq_id=e1.seq_id, limit=1)
    assert len(page) == 1
    assert page[0].event_type == "e2"


async def test_failure_ledger_upsert_dedup_and_cosine_isolation(
    store: PostgresSearchStore,
) -> None:
    s1 = await store.create_session(_make_task("t1", "code_git"), SessionCaps())
    s2 = await store.create_session(_make_task("t2", "code_git"), SessionCaps())
    n1, n2 = uuid4(), uuid4()

    # Wrong vector dimension must raise ValueError.
    with pytest.raises(ValueError):
        await store.upsert_lesson(
            FailureLesson(
                session_id=s1.session_id,
                domain="code_git",
                hypothesis="bad",
                error_signature="bad_dim",
                root_cause_lesson="bad",
                embedding_model="mock",
                embedding=(1.0, 0.0),
            )
        )

    vec_lock = deterministic_embedding("deadlock mutex thread lock contention", dim=TEST_DIM)
    vec_sql = deterministic_embedding("postgres syntax error invalid column", dim=TEST_DIM)

    # First insert + conflict upsert on same (session_id, error_signature).
    l1 = await store.upsert_lesson(
        FailureLesson(
            session_id=s1.session_id,
            domain="code_git",
            hypothesis="lock both mutexes",
            error_signature="sig_deadlock",
            root_cause_lesson="Initial lesson",
            embedding_model="mock",
            embedding=vec_lock,
            occurrence_count=1,
            node_ids=(n1,),
        )
    )
    assert l1.occurrence_count == 1

    l1_updated = await store.upsert_lesson(
        FailureLesson(
            session_id=s1.session_id,
            domain="code_git",
            hypothesis="lock both mutexes again",
            error_signature="sig_deadlock",
            root_cause_lesson="Acquire locks in canonical order",
            embedding_model="mock",
            embedding=vec_lock,
            occurrence_count=2,
            node_ids=(n1, n2),
        )
    )
    assert l1_updated.occurrence_count == 3
    assert len(l1_updated.node_ids) == 2
    assert set(l1_updated.node_ids) == {n1, n2}
    assert l1_updated.root_cause_lesson == "Acquire locks in canonical order"

    # Second distinct lesson in s1/code_git.
    await store.upsert_lesson(
        FailureLesson(
            session_id=s1.session_id,
            domain="code_git",
            hypothesis="raw sql concat",
            error_signature="sig_sql_err",
            root_cause_lesson="Use parameterized queries",
            embedding_model="mock",
            embedding=vec_sql,
            node_ids=(n2,),
        )
    )

    # Same vector in different domain AND in different session must be strictly excluded.
    await store.upsert_lesson(
        FailureLesson(
            session_id=s1.session_id,
            domain="other_domain",
            hypothesis="other domain lock",
            error_signature="sig_other_domain",
            root_cause_lesson="Do not leak across domains",
            embedding_model="mock",
            embedding=vec_lock,
        )
    )
    await store.upsert_lesson(
        FailureLesson(
            session_id=s2.session_id,
            domain="code_git",
            hypothesis="other session lock",
            error_signature="sig_other_session",
            root_cause_lesson="Do not leak across sessions",
            embedding_model="mock",
            embedding=vec_lock,
        )
    )

    matches = await store.query_similar(
        s1.session_id,
        "code_git",
        vec_lock,
        top_k=5,
    )
    assert len(matches) == 2
    assert matches[0].lesson.error_signature == "sig_deadlock"
    assert matches[0].cosine_distance <= matches[1].cosine_distance
    assert matches[0].cosine_distance == pytest.approx(0.0, abs=1e-5)
    assert all(m.lesson.session_id == s1.session_id for m in matches)
    assert all(m.lesson.domain == "code_git" for m in matches)

    # top_k=1 returns only nearest match.
    top1 = await store.query_similar(s1.session_id, "code_git", vec_lock, top_k=1)
    assert len(top1) == 1
    assert top1[0].lesson.error_signature == "sig_deadlock"


async def test_register_vector_leaves_connection_idle_and_commits_writes(
    store: PostgresSearchStore,
) -> None:
    """F1 regression: register_vector_async must not leave non-autocommit conn INTRANS."""
    store._registered_conns.clear()
    async with store._connection() as conn:
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

    # Force re-registration right before a transactional write and confirm it commits.
    store._registered_conns.clear()
    created = await store.create_session(_make_task("task-f1-commit"), SessionCaps())
    fetched = await store.get_session(created.session_id)
    assert fetched is not None
    assert fetched.session_id == created.session_id
    assert fetched.task_spec.task_id == "task-f1-commit"


async def test_append_event_distinguishes_missing_node_vs_missing_session(
    store: PostgresSearchStore,
) -> None:
    """F2 regression: missing event.node_id raises NodeNotFoundError, not SessionNotFoundError."""
    s1 = await store.create_session(_make_task("task-f2-s1"), SessionCaps())
    s2 = await store.create_session(_make_task("task-f2-s2"), SessionCaps())
    n2 = await store.add_node(
        SearchNode(session_id=s2.session_id, state_ref=StateRef(ref_id="sha-n2", domain="code_git"))
    )

    # Valid session + nonexistent node_id -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.append_event(
            SessionEvent(session_id=s1.session_id, node_id=uuid4(), event_type="missing_node")
        )

    # Valid session + node_id belonging to another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.append_event(
            SessionEvent(session_id=s1.session_id, node_id=n2.node_id, event_type="cross_session")
        )

    # Nonexistent session + node_id=None -> SessionNotFoundError.
    with pytest.raises(SessionNotFoundError):
        await store.append_event(
            SessionEvent(session_id=uuid4(), node_id=None, event_type="missing_session")
        )

    # Nonexistent session + nonexistent node_id -> SessionNotFoundError.
    with pytest.raises(SessionNotFoundError):
        await store.append_event(
            SessionEvent(session_id=uuid4(), node_id=uuid4(), event_type="missing_both")
        )


async def test_cross_session_isolation_in_add_node_add_hint_and_checkpoint_step(
    store: PostgresSearchStore,
) -> None:
    """F3 regression: cross-session node/lesson/event references must be rejected."""
    s1 = await store.create_session(_make_task("task-f3-s1"), SessionCaps())
    s2 = await store.create_session(_make_task("task-f3-s2"), SessionCaps())
    n1 = await store.add_node(
        SearchNode(session_id=s1.session_id, state_ref=StateRef(ref_id="sha-s1", domain="code_git"))
    )
    n2 = await store.add_node(
        SearchNode(session_id=s2.session_id, state_ref=StateRef(ref_id="sha-s2", domain="code_git"))
    )

    # 1. add_node with parent_id from another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.add_node(
            SearchNode(
                session_id=s1.session_id,
                parent_id=n2.node_id,
                depth=1,
                state_ref=StateRef(ref_id="sha-cross-parent", domain="code_git"),
            )
        )

    # 2. add_hint with node_id from another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.add_hint(s1.session_id, "cross-session hint", node_id=n2.node_id)

    # 3. checkpoint_step with node.parent_id from another session -> NodeNotFoundError.
    cross_parent_child = SearchNode(
        session_id=s1.session_id,
        parent_id=n2.node_id,
        depth=1,
        state_ref=StateRef(ref_id="sha-cp-cross-parent", domain="code_git"),
    )
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=cross_parent_child.node_id,
                node=cross_parent_child,
            )
        )
    assert await store.get_node(cross_parent_child.node_id) is None

    # 4. checkpoint_step with posterior_target_node_id from another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                posterior_action="gen",
                posterior_target_node_id=n2.node_id,
                posterior_reward=1.0,
                increment_iteration=True,
            )
        )
    n2_post = await store.get_posterior(n2.node_id)
    assert n2_post.gen_pulls == 0
    assert n2_post.cont_pulls == 0

    # 5. checkpoint_step with failure_lesson belonging to another session -> ValueError.
    cross_lesson = FailureLesson(
        session_id=s2.session_id,
        domain="code_git",
        hypothesis="cross",
        error_signature="sig_cross_lesson",
        root_cause_lesson="must not upsert into s2",
        embedding_model="mock",
        embedding=deterministic_embedding("cross lesson", dim=TEST_DIM),
    )
    with pytest.raises(ValueError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                failure_lessons=(cross_lesson,),
                increment_iteration=True,
            )
        )

    # 6. checkpoint_step with event belonging to another session -> ValueError.
    with pytest.raises(ValueError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                events=(SessionEvent(session_id=s2.session_id, event_type="cross_event"),),
                increment_iteration=True,
            )
        )
    assert await store.list_events(s2.session_id) == []

    # 7. checkpoint_step with event.node_id from another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                events=(
                    SessionEvent(
                        session_id=s1.session_id,
                        node_id=n2.node_id,
                        event_type="cross_event_node",
                    ),
                ),
                increment_iteration=True,
            )
        )
    assert await store.list_events(s1.session_id) == []

    # 8. checkpoint_step with best_node_id from another session -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                best_node_id=n2.node_id,
            )
        )

    # 9. checkpoint_step with checkpoint.node.node_id != checkpoint.node_id -> ValueError.
    with pytest.raises(ValueError, match="node_id"):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                node=SearchNode(
                    node_id=n2.node_id,
                    session_id=s1.session_id,
                    state_ref=StateRef(ref_id="sha-mismatch", domain="code_git"),
                ),
            )
        )

    # 10. checkpoint_step with failure_lesson cross-session node_id -> NodeNotFoundError.
    with pytest.raises(NodeNotFoundError):
        await store.checkpoint_step(
            StepCheckpoint(
                session_id=s1.session_id,
                node_id=n1.node_id,
                failure_lessons=(
                    FailureLesson(
                        session_id=s1.session_id,
                        domain="code_git",
                        hypothesis="cross node_id in lesson",
                        error_signature="sig_cross_lesson_node",
                        root_cause_lesson="must not link another session's node",
                        embedding_model="mock",
                        embedding=deterministic_embedding("cross lesson node", dim=TEST_DIM),
                        node_ids=(n2.node_id,),
                    ),
                ),
            )
        )

    # 11. record_usage with cross-session or missing node_id -> NodeNotFoundError.
    for bad_node_id in (n2.node_id, uuid4()):
        with pytest.raises(NodeNotFoundError):
            await store.record_usage(
                s1.session_id,
                UsageRecord(
                    node_id=bad_node_id,
                    role_slot=RoleSlot.PROBE_MODEL,
                    role=Role.PROBE_SYNTHESIZER,
                    provider="openai",
                    model="gpt-5",
                    input_tokens=10,
                    output_tokens=5,
                    usd_cost=0.01,
                ),
            )

    # 12. update_session_status with cross-session or missing best_node_id -> NodeNotFoundError.
    for bad_best_id in (n2.node_id, uuid4()):
        with pytest.raises(NodeNotFoundError):
            await store.update_session_status(
                s1.session_id,
                SessionStatus.PAUSED_USER,
                best_node_id=bad_best_id,
            )

    # Confirm s1 was never mutated by any of the rolled-back operations.
    s1_after = await store.get_session(s1.session_id)
    assert s1_after is not None
    assert s1_after.iterations_completed == 0
    assert s1_after.best_node_id is None
    assert s1_after.status == SessionStatus.RUNNING
