"""Post-merge integration tests for Part 1 (Slices 1-3) + Domain Isolation AST check."""

from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio

from smartllm.adapters.code_git import CodeGitAdapter
from smartllm.config import preset_config
from smartllm.core.budget import (
    BudgetController,
    IterationSignal,
    StagnationCircuitBreaker,
)
from smartllm.core.router import EffortRouter
from smartllm.memory.models import SessionCaps, StepCheckpoint
from smartllm.memory.postgres import PostgresSearchStore
from smartllm.providers.base import EmbeddingTask, ModelClient, ModelRequest
from smartllm.types import (
    ActionOrigin,
    EconomicMode,
    FailureLesson,
    ModelOutput,
    NodeStatus,
    RoleSlot,
    SearchNode,
    SessionEvent,
    SessionStatus,
    TaskSpec,
)
from tests.fakes import MockEmbeddingClient, MockModelClient

DEFAULT_DSN = "postgresql://smartllm:smartllm@localhost:5432/smartllm"
INTEGRATION_DIM = 16


def _base_dsn() -> str:
    return os.environ.get("SMARTLLM_DATABASE_URL", DEFAULT_DSN)


def _dsn_for_schema(base_dsn: str, schema: str) -> str:
    parsed = urlsplit(base_dsn)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "options"]
    params.append(("options", f"-csearch_path={schema},public"))
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(params), parsed.fragment)
    )


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _create_temp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "integration_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Integration Tester")
    _git(repo, "config", "user.email", "integration@example.com")

    (repo / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        "\n"
        "def sub(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_calc.py").write_text(
        "from calc import add, sub\n"
        "\n"
        "def test_add() -> None:\n"
        "    assert add(4, 2) == 6\n"
        "\n"
        "def test_sub() -> None:\n"
        "    assert sub(4, 2) == 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial buggy calc")
    return repo


@pytest.fixture(scope="module")
def _asyncio_loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Use SelectorEventLoop on Windows because psycopg 3 async rejects ProactorEventLoop."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop
    return None


@pytest_asyncio.fixture
async def integration_dsn() -> AsyncIterator[str]:
    base_dsn = _base_dsn()
    schema = f"test_int_{uuid4().hex[:12]}"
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


async def test_end_to_end_part1_flow(integration_dsn: str, tmp_path: Path) -> None:
    """Exercise Config -> Postgres -> CodeGitAdapter -> EffortRouter -> Budget -> Breaker."""
    cfg = preset_config("flash_effort_split")
    repo = _create_temp_repo(tmp_path)
    host_head = _git(repo, "rev-parse", "HEAD")

    pytest_cmd = f'"{sys.executable}" -m pytest -q'
    task = TaskSpec(
        task_id="int-calc-fix",
        domain="code_git",
        prompt="Fix add() and sub() in calc.py without modifying tests/",
        repo_path=str(repo),
        base_ref="HEAD",
        verify_commands=(pytest_cmd,),
        protected_paths=("tests/*",),
    )

    partial_fix = (
        "<<<FILE calc.py>>>\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def sub(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "<<<END>>>\n"
    )
    full_fix = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,5 +1,5 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
        " \n"
        " def sub(a: int, b: int) -> int:\n"
        "-    return a + b\n"
        "+    return a - b\n"
    )

    def responder(req: ModelRequest, attempt: int) -> str:
        return partial_fix if attempt == 1 else full_fix

    mock_model = MockModelClient(responder=responder)
    mock_embed = MockEmbeddingClient(dim=INTEGRATION_DIM)
    clients: dict[RoleSlot, ModelClient] = {slot: mock_model for slot in RoleSlot}

    caps = SessionCaps(
        max_usd_budget=cfg.session.max_usd_budget,
        max_total_tokens=cfg.session.max_total_tokens,
        max_wall_clock_minutes=cfg.session.max_wall_clock_minutes,
        max_iterations=cfg.session.max_iterations,
        stagnation_window_k=cfg.session.stagnation_window_k,
    )
    budget = BudgetController(caps, mode=EconomicMode.METERED_API)
    breaker = StagnationCircuitBreaker(window_k=caps.stagnation_window_k)
    router = EffortRouter(cfg, clients=clients, budget_controller=budget)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "worktrees")

    store = PostgresSearchStore(integration_dsn, embedding_dim=INTEGRATION_DIM)
    peer_store = PostgresSearchStore(integration_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    await peer_store.open()
    try:
        await store.init_schema(embedding_dim=INTEGRATION_DIM)
        session = await store.create_session(task, caps, mode=cfg.session.mode)
        sid = session.session_id

        root_state = await adapter.snapshot_initial_state(task)
        root_node = await store.add_node(
            SearchNode(
                session_id=sid,
                state_ref=root_state,
                hypothesis="initial state",
                strategy_tag="root",
                action_origin=ActionOrigin.ROOT,
            )
        )

        # Fan out 2 GEN requests sharing byte-identical shared_prefix.
        gen_reqs = router.build_gen_requests(
            task,
            "Both test_add and test_sub currently fail.",
            branch_width=2,
            node_id=root_node.node_id,
        )
        assert len(gen_reqs) == 2
        assert gen_reqs[0].shared_prefix == gen_reqs[1].shared_prefix

        responses = await router.fan_out(gen_reqs)
        assert len(responses) == 2

        best_node_id = root_node.node_id
        for idx, resp in enumerate(responses):
            env = await adapter.isolate_env(root_state)
            try:
                child_state = await adapter.apply_candidate(
                    env,
                    ModelOutput(
                        raw_text=resp.text,
                        patch_text=resp.text,
                        hypothesis=f"candidate-{idx}",
                        strategy_tag=f"strategy-{idx}",
                    ),
                )
                signal = await adapter.verify_deterministic(env, child_state)
                critic_ctx = await adapter.render_for_critic(root_state, child_state, signal)
                assert "calc.py" in critic_ctx

                child_node = SearchNode(
                    session_id=sid,
                    parent_id=root_node.node_id,
                    depth=1,
                    state_ref=child_state,
                    hypothesis=f"candidate-{idx}",
                    strategy_tag=f"strategy-{idx}",
                    action_origin=ActionOrigin.GEN,
                )

                lessons: tuple[FailureLesson, ...] = ()
                if not signal.passed_all:
                    emb = await mock_embed.embed(
                        f"{signal.error_signature} {signal.error_excerpt}",
                        EmbeddingTask.DOCUMENT,
                    )
                    lessons = (
                        FailureLesson(
                            session_id=sid,
                            domain=task.domain,
                            hypothesis=child_node.hypothesis,
                            error_signature=signal.error_signature or "partial-fail",
                            root_cause_lesson="sub() still uses addition instead of subtraction",
                            embedding_model=mock_embed.model_name,
                            embedding=emb,
                            node_ids=(child_node.node_id,),
                        ),
                    )
                else:
                    best_node_id = child_node.node_id

                event = SessionEvent(
                    session_id=sid,
                    node_id=child_node.node_id,
                    event_type="candidate_verified",
                    payload={
                        "stage": signal.stage_reached.value,
                        "score": signal.deterministic_score,
                        "passed_all": signal.passed_all,
                    },
                )
                await store.checkpoint_step(
                    StepCheckpoint(
                        session_id=sid,
                        node_id=child_node.node_id,
                        node=child_node,
                        status=NodeStatus.VERIFIED,
                        grounding=signal,
                        distilled_summary=f"score={signal.deterministic_score}",
                        visit_count_delta=1,
                        posterior_action="gen",
                        posterior_target_node_id=root_node.node_id,
                        posterior_reward=signal.deterministic_score,
                        usage_records=(resp.usage,),
                        failure_lessons=lessons,
                        events=(event,),
                        active_compute_seconds_delta=1.25,
                        increment_iteration=True,
                        best_node_id=best_node_id,
                    )
                )

                budget.add_active_compute_seconds(1.25)
                budget.record_iteration()
                br_state = breaker.observe(
                    IterationSignal(
                        stage_reached=signal.stage_reached,
                        passed_checks=signal.passed_checks,
                        best_score=signal.deterministic_score,
                        error_signatures=(signal.error_signature,)
                        if signal.error_signature
                        else (),
                    )
                )
                assert br_state.tripped is False
            finally:
                await adapter.release_env(env)

        # Verify BudgetController matches persisted SessionRecord accounting.
        final_session = await store.get_session(sid)
        assert final_session is not None
        snap = budget.snapshot()
        assert final_session.spent_tokens == snap.total_tokens
        assert final_session.spent_thought_tokens == snap.thought_tokens
        assert final_session.spent_usd == pytest.approx(snap.total_usd)
        assert final_session.iterations_completed == 2
        assert final_session.best_node_id == best_node_id
        assert best_node_id != root_node.node_id

        # Verify separated posteriors on root (GEN updated twice, CONT untouched).
        root_post = await store.get_posterior(root_node.node_id)
        assert root_post.gen_pulls == 2
        assert root_post.cont_pulls == 0

        # Verify FailureLedger cosine retrieval finds the partial-failure lesson.
        q_emb = await mock_embed.embed("test_sub failure assertion", EmbeddingTask.QUERY)
        matches = await store.query_similar(sid, task.domain, q_emb, top_k=3)
        assert len(matches) == 1
        assert "subtraction" in matches[0].lesson.root_cause_lesson

        # Verify cross-process pause_requested roundtrip.
        await store.set_pause_requested(sid, True)
        assert await peer_store.is_pause_requested(sid) is True
        await peer_store.update_session_status(
            sid,
            SessionStatus.SOLVED,
            stop_reason="tier0_tests_passed",
            best_node_id=best_node_id,
        )
        reloaded = await store.get_session(sid)
        assert reloaded is not None
        assert reloaded.status == SessionStatus.SOLVED

        # Verify host git repo is clean with zero leftover worktrees.
        assert _git(repo, "rev-parse", "HEAD") == host_head
        assert _git(repo, "status", "--porcelain") == ""
        wt_lines = [
            line
            for line in _git(repo, "worktree", "list", "--porcelain").splitlines()
            if line.startswith("worktree ")
        ]
        assert len(wt_lines) == 1
    finally:
        await peer_store.close()
        await store.close()


def test_domain_isolation_ast_check() -> None:
    """Invariant #2: smartllm/memory/ and smartllm/core/ MUST NOT import forbidden modules."""
    forbidden = {"subprocess", "git", "docker", "pytest"}
    repo_root = Path(__file__).resolve().parents[1]
    target_dirs = [repo_root / "smartllm" / "memory", repo_root / "smartllm" / "core"]

    violations: list[str] = []
    files_checked = 0
    for target_dir in target_dirs:
        assert target_dir.is_dir(), f"Missing expected package directory: {target_dir}"
        for py_file in sorted(target_dir.rglob("*.py")):
            files_checked += 1
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in forbidden:
                            rel = py_file.relative_to(repo_root)
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in forbidden:
                        rel = py_file.relative_to(repo_root)
                        violations.append(f"{rel}:{node.lineno} imports from {node.module}")

    assert files_checked > 0
    assert violations == [], "Domain isolation violated:\n" + "\n".join(violations)
