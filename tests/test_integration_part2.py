"""Post-merge integration tests for Part 2 (Slices 4-5) + Domain Isolation AST check."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID, uuid4

import psycopg
import pytest
import pytest_asyncio

from smartllm.adapters.code_git import CodeGitAdapter
from smartllm.config import SmartLLMConfig, preset_config
from smartllm.core.ab_mcts import ABMCTSSelector
from smartllm.core.budget import BudgetController
from smartllm.core.orchestrator import Orchestrator, RubricRequiredError
from smartllm.core.router import EffortRouter
from smartllm.eval.harness import BaselineKind, BenchmarkHarness
from smartllm.interface.cli import run_cli_async
from smartllm.interface.events import JsonlEventSink
from smartllm.interface.telemetry import build_telemetry_snapshot, render_telemetry
from smartllm.memory.models import SessionCaps, StepCheckpoint
from smartllm.memory.postgres import PostgresSearchStore
from smartllm.providers.base import ModelClient, ModelRequest
from smartllm.types import (
    EconomicMode,
    EnvHandle,
    GroundingSignal,
    ModelOutput,
    ProbeInput,
    ProbeResult,
    Role,
    RoleSlot,
    RubricCriterion,
    RunResult,
    SessionRecord,
    StateRef,
    TaskSpec,
    VerificationStage,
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


def _worktree_count(repo: Path) -> int:
    out = _git(repo, "worktree", "list", "--porcelain")
    return sum(1 for line in out.splitlines() if line.startswith("worktree "))


def _create_buggy_repo(tmp_path: Path, name: str = "part2_repo") -> Path:
    repo = tmp_path / name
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


PARTIAL_FIX_BLOCK = (
    "<<<FILE calc.py>>>\n"
    "def add(a: int, b: int) -> int:\n"
    "    return a + b\n"
    "\n"
    "def sub(a: int, b: int) -> int:\n"
    "    return a + b\n"
    "<<<END>>>\n"
)

FULL_FIX_BLOCK_A = (
    "<<<FILE calc.py>>>\n"
    "def add(a: int, b: int) -> int:\n"
    "    return a + b\n"
    "\n"
    "def sub(a: int, b: int) -> int:\n"
    "    return a - b\n"
    "<<<END>>>\n"
)

FULL_FIX_BLOCK_B = (
    "<<<FILE calc.py>>>\n"
    "def add(a: int, b: int) -> int:\n"
    "    return int(a + b)\n"
    "\n"
    "def sub(a: int, b: int) -> int:\n"
    "    return int(a - b)\n"
    "<<<END>>>\n"
)


@pytest.fixture(scope="module")
def _asyncio_loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Use SelectorEventLoop on Windows because psycopg 3 async rejects ProactorEventLoop."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop
    return None


@pytest_asyncio.fixture
async def part2_dsn() -> AsyncIterator[str]:
    base_dsn = _base_dsn()
    schema = f"test_int2_{uuid4().hex[:12]}"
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


def _build_live_orchestrator(
    *,
    cfg: SmartLLMConfig,
    store: PostgresSearchStore,
    adapter: CodeGitAdapter,
    mock_client: MockModelClient,
    mock_embed: MockEmbeddingClient,
    sink: JsonlEventSink | None = None,
) -> Orchestrator:
    caps = SessionCaps(
        max_usd_budget=cfg.session.max_usd_budget,
        max_total_tokens=cfg.session.max_total_tokens,
        max_wall_clock_minutes=cfg.session.max_wall_clock_minutes,
        max_iterations=cfg.session.max_iterations,
        stagnation_window_k=cfg.session.stagnation_window_k,
    )
    budget = BudgetController(caps, mode=cfg.session.mode)
    clients: dict[RoleSlot, ModelClient] = {slot: mock_client for slot in RoleSlot}
    router = EffortRouter(cfg, clients=clients, budget_controller=budget)
    return Orchestrator(
        config=cfg,
        store=store,
        failure_ledger=store,
        adapter=adapter,
        router=router,
        embeddings=mock_embed,
        selector=ABMCTSSelector(),
        event_sink=sink,
    )


async def test_e2e_orchestrator_pause_steering_resume_and_solve(
    part2_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 1: Buggy git repo -> partial fail + lesson -> pause -> hint/prune -> resume."""
    repo = _create_buggy_repo(tmp_path, "repo_s1")
    host_head = _git(repo, "rev-parse", "HEAD")
    pytest_cmd = f'"{sys.executable}" -m pytest -q'
    task = TaskSpec(
        task_id="int2-pause-resume",
        domain="code_git",
        prompt="Fix add() and sub() in calc.py without modifying tests/",
        repo_path=str(repo),
        base_ref="HEAD",
        verify_commands=(pytest_cmd,),
        protected_paths=("tests/*",),
    )

    cfg = preset_config("flash_effort_split")
    cfg = cfg.model_copy(
        update={
            "session": cfg.session.model_copy(
                update={"max_usd_budget": 2.0, "max_iterations": 10, "stagnation_window_k": 5}
            )
        }
    )
    store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    peer_store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    await peer_store.open()
    try:
        await store.init_schema(embedding_dim=INTEGRATION_DIM)
        adapter = CodeGitAdapter(worktree_root=tmp_path / "wt_s1")
        mock_embed = MockEmbeddingClient(dim=INTEGRATION_DIM)

        phase = "failing"
        gen_counter = 0
        probe_synth_called = False

        def responder(req: ModelRequest, attempt: int) -> str:
            nonlocal gen_counter, probe_synth_called
            if req.role == Role.PLANNER:
                return '{"difficulty": "medium", "branch_width": 2}'
            if req.role == Role.PROBE_SYNTHESIZER:
                probe_synth_called = True
                return json.dumps(
                    [
                        {
                            "probe_id": "probe-neg",
                            "description": "Check negative subtraction",
                            "payload": (
                                "from calc import sub\n"
                                "def test_probe_neg() -> None:\n"
                                "    assert sub(1, 5) == -4\n"
                            ),
                        }
                    ]
                )
            if req.role == Role.CRITIC:
                if phase == "failing":
                    # Trigger cross-process pause right after first failure evaluation.
                    return json.dumps(
                        {
                            "selected_node_id": None,
                            "accepted": False,
                            "rationale": "sub() still adds instead of subtracting",
                            "scores": {},
                            "lessons": [
                                {
                                    "hypothesis": "fix add only",
                                    "error_signature": "sig_sub_fail",
                                    "root_cause_lesson": "sub() returns a + b instead of a - b",
                                }
                            ],
                        }
                    )
                # In solving phase, accept the first node UUID mentioned in Critic prompt.
                for line in req.prompt.splitlines():
                    for token in line.replace(":", " ").replace(",", " ").split():
                        try:
                            uid = UUID(token.strip("[]()'\""))
                            return json.dumps(
                                {
                                    "selected_node_id": str(uid),
                                    "accepted": True,
                                    "rationale": "Clean fix passes all tests and probes",
                                    "scores": {str(uid): 1.0},
                                }
                            )
                        except ValueError:
                            continue
                return "{}"
            # Expander / Escalation
            gen_counter += 1
            if phase == "failing":
                # After 1st iteration's critic finishes, request pause via peer_store
                # once we enter next expansion or simulate pause right away:
                return PARTIAL_FIX_BLOCK
            return FULL_FIX_BLOCK_A if gen_counter % 2 == 1 else FULL_FIX_BLOCK_B

        mock_client = MockModelClient(responder=responder)
        sink = JsonlEventSink(tmp_path / "s1_events.jsonl")
        orch = _build_live_orchestrator(
            cfg=cfg,
            store=store,
            adapter=adapter,
            mock_client=mock_client,
            mock_embed=mock_embed,
            sink=sink,
        )

        # Cross-process pause right after iteration 1 commits its StepCheckpoint.
        orig_checkpoint = store.checkpoint_step
        pause_triggered = False

        async def checkpoint_and_pause(checkpoint: StepCheckpoint) -> SessionRecord:
            nonlocal pause_triggered
            rec = await orig_checkpoint(checkpoint)
            if phase == "failing" and not pause_triggered and rec.iterations_completed >= 1:
                pause_triggered = True
                await peer_store.set_pause_requested(checkpoint.session_id, True)
            return rec

        monkeypatch.setattr(store, "checkpoint_step", checkpoint_and_pause)

        res1 = await orch.run(task)
        sid = res1.session_id
        assert res1.solved is False
        assert res1.stop_reason == "paused_user"

        sess1 = await store.get_session(sid)
        assert sess1 is not None
        assert sess1.status.value == "paused_user"
        assert sess1.iterations_completed >= 1

        nodes1 = await store.list_session_nodes(sid)
        assert len(nodes1) >= 2
        snap1 = build_telemetry_snapshot(sess1, nodes1)
        rendered1 = render_telemetry(snap1)
        assert str(sid) in rendered1

        # Human steering: inject hint + prune a non-root branch.
        hint = await peer_store.add_hint(sid, "Use subtraction operator in sub()")
        assert hint.guidance == "Use subtraction operator in sub()"
        non_root = [n for n in nodes1 if n.parent_id is not None]
        assert len(non_root) >= 1
        pruned_ids = await peer_store.prune_subtree(non_root[0].node_id)
        assert non_root[0].node_id in pruned_ids

        # Resume with widened search and fixing patches -> Tier 0 + Tier 1 Probe + Tier 2 Arbiter.
        phase = "solving"
        await peer_store.set_pause_requested(sid, False)
        res2 = await orch.resume(sid, add_usd=1.0, add_iterations=10, widen=True)
        assert res2.solved is True
        assert res2.oracle_solved is True
        assert res2.stop_reason == "solved"
        assert probe_synth_called is True

        final_sess = await store.get_session(sid)
        assert final_sess is not None
        assert final_sess.status.value == "solved"

        # Verify host git repo untouched and 0 leftover worktrees.
        assert _git(repo, "rev-parse", "HEAD") == host_head
        assert _git(repo, "status", "--porcelain") == ""
        assert _worktree_count(repo) == 1
    finally:
        await peer_store.close()
        await store.close()


async def test_e2e_stagnation_circuit_breaker_and_escalation_resume(
    part2_dsn: str, tmp_path: Path
) -> None:
    """Scenario 2: K=2 stagnation auto-pause -> telemetry 3 options -> resume(escalate=True)."""
    repo = _create_buggy_repo(tmp_path, "repo_s2")
    pytest_cmd = f'"{sys.executable}" -m pytest -q'
    task = TaskSpec(
        task_id="int2-stagnation",
        domain="code_git",
        prompt="Fix calc.py",
        repo_path=str(repo),
        base_ref="HEAD",
        verify_commands=(pytest_cmd,),
        protected_paths=("tests/*",),
    )

    cfg = preset_config("flash_effort_split")
    cfg = cfg.model_copy(
        update={
            "session": cfg.session.model_copy(
                update={"stagnation_window_k": 2, "max_iterations": 15, "max_usd_budget": 3.0}
            )
        }
    )

    store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    try:
        await store.init_schema(embedding_dim=INTEGRATION_DIM)
        adapter = CodeGitAdapter(worktree_root=tmp_path / "wt_s2")
        escalation_calls = 0

        def responder(req: ModelRequest, attempt: int) -> str:
            nonlocal escalation_calls
            if req.role == Role.PLANNER:
                return '{"difficulty": "easy", "branch_width": 1}'
            if req.role == Role.ESCALATION_WORKER:
                escalation_calls += 1
                return FULL_FIX_BLOCK_A
            if req.role == Role.CRITIC:
                for line in req.prompt.splitlines():
                    for token in line.replace(":", " ").replace(",", " ").split():
                        try:
                            uid = UUID(token.strip("[]()'\""))
                            if escalation_calls > 0:
                                return json.dumps(
                                    {
                                        "selected_node_id": str(uid),
                                        "accepted": True,
                                        "rationale": "Escalated fix passes all checks",
                                        "scores": {str(uid): 1.0},
                                    }
                                )
                            return json.dumps(
                                {
                                    "selected_node_id": str(uid),
                                    "accepted": False,
                                    "rationale": "Still failing",
                                    "scores": {str(uid): 0.4},
                                }
                            )
                        except ValueError:
                            continue
                return "{}"
            # Regular worker always outputs unchanged buggy partial patch -> triggers stagnation.
            return PARTIAL_FIX_BLOCK

        orch = _build_live_orchestrator(
            cfg=cfg,
            store=store,
            adapter=adapter,
            mock_client=MockModelClient(responder=responder),
            mock_embed=MockEmbeddingClient(dim=INTEGRATION_DIM),
        )
        res_stag = await orch.run(task)
        assert res_stag.solved is False
        assert res_stag.stop_reason == "paused_stagnation"
        assert escalation_calls == 0

        sess = await store.get_session(res_stag.session_id)
        assert sess is not None
        assert sess.status.value == "paused_stagnation"
        nodes = await store.list_session_nodes(res_stag.session_id)
        snap = build_telemetry_snapshot(sess, nodes)
        text = render_telemetry(snap)
        assert "(a)" in text and "(b)" in text and "(c)" in text

        res_esc = await orch.resume(
            res_stag.session_id,
            add_usd=1.0,
            add_iterations=5,
            escalate=True,
        )
        assert escalation_calls >= 1
        assert res_esc.solved is True
        assert res_esc.oracle_solved is True
        assert _worktree_count(repo) == 1
    finally:
        await store.close()


async def test_e2e_upfront_rubric_gate_with_live_postgres(part2_dsn: str) -> None:
    """Scenario 3: Non-deterministic adapter blocks without rubric and runs with rubric."""

    class _OpenEndedAdapter:
        @property
        def domain_name(self) -> str:
            return "open_ended"

        @property
        def has_deterministic_tier0(self) -> bool:
            return False

        async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
            return StateRef(ref_id="root", domain="open_ended")

        async def isolate_env(self, state: StateRef) -> EnvHandle:
            return EnvHandle(env_id="e1", workdir="/tmp/e1", state_ref=state)

        async def release_env(self, env: EnvHandle) -> None:
            return None

        async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
            return StateRef(ref_id="c1", domain="open_ended", metadata={"raw": output.raw_text})

        async def verify_deterministic(
            self, env: EnvHandle, state: StateRef
        ) -> GroundingSignal:
            return GroundingSignal(
                passed_all=True,
                stage_reached=VerificationStage.TESTS_PASSED,
                deterministic_score=1.0,
            )

        async def run_probe(
            self, env: EnvHandle, state: StateRef, probe: ProbeInput
        ) -> ProbeResult:
            return ProbeResult(
                probe_id=probe.probe_id,
                candidate_node_id=uuid4(),
                exit_code=0,
                stdout="",
                stderr="",
            )

        async def render_for_critic(
            self, parent: StateRef, child: StateRef, signal: GroundingSignal
        ) -> str:
            return str(child.metadata.get("raw", ""))

    cfg = preset_config("flash_effort_split")
    cfg = cfg.model_copy(
        update={"session": cfg.session.model_copy(update={"max_iterations": 2})}
    )
    store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    try:
        await store.init_schema(embedding_dim=INTEGRATION_DIM)
        client = MockModelClient(
            responder=lambda req, att: (
                '{"difficulty": "easy", "branch_width": 1}'
                if req.role == Role.PLANNER
                else (
                    json.dumps(
                        {
                            "selected_node_id": None,
                            "accepted": False,
                            "rationale": "Draft checked",
                            "scores": {},
                        }
                    )
                    if req.role == Role.CRITIC
                    else "Draft architecture memo"
                )
            )
        )
        budget = BudgetController(
            SessionCaps(max_iterations=cfg.session.max_iterations),
            mode=cfg.session.mode,
        )
        router = EffortRouter(cfg, clients={s: client for s in RoleSlot}, budget_controller=budget)
        orch = Orchestrator(
            config=cfg,
            store=store,
            failure_ledger=store,
            adapter=_OpenEndedAdapter(),
            router=router,
            embeddings=MockEmbeddingClient(dim=INTEGRATION_DIM),
        )

        with pytest.raises(RubricRequiredError):
            await orch.run(
                TaskSpec(task_id="oe-no-rubric", domain="open_ended", prompt="Write memo")
            )
        assert len(client.calls) == 0

        res = await orch.run(
            TaskSpec(
                task_id="oe-with-rubric",
                domain="open_ended",
                prompt="Write memo",
                rubric_criteria=(
                    RubricCriterion(criterion_id="c1", description="Clear trade-offs"),
                ),
            )
        )
        assert len(client.calls) > 0
        assert await store.get_session(res.session_id) is not None
    finally:
        await store.close()


async def test_e2e_cli_steering_and_dual_regime_benchmark_harness(
    part2_dsn: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scenario 4: CLI steering against live Postgres + dual-regime BenchmarkHarness."""
    repo = _create_buggy_repo(tmp_path, "repo_s4")
    pytest_cmd = f'"{sys.executable}" -m pytest -q'

    store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    try:
        adapter = CodeGitAdapter(worktree_root=tmp_path / "wt_s4")
        mock_embed = MockEmbeddingClient(dim=INTEGRATION_DIM)

        def cli_responder(req: ModelRequest, attempt: int) -> str:
            if req.role == Role.PLANNER:
                return '{"difficulty": "easy", "branch_width": 1}'
            if req.role == Role.CRITIC:
                for line in req.prompt.splitlines():
                    for token in line.replace(":", " ").replace(",", " ").split():
                        try:
                            uid = UUID(token.strip("[]()'\""))
                            return json.dumps(
                                {
                                    "selected_node_id": str(uid),
                                    "accepted": True,
                                    "rationale": "Solved via CLI",
                                    "scores": {str(uid): 1.0},
                                }
                            )
                        except ValueError:
                            continue
                return "{}"
            return FULL_FIX_BLOCK_A

        client = MockModelClient(responder=cli_responder)

        def store_factory(cfg: SmartLLMConfig) -> PostgresSearchStore:
            return store

        def orch_factory(cfg: SmartLLMConfig, s: Any, **kwargs: Any) -> Orchestrator:
            return _build_live_orchestrator(
                cfg=cfg,
                store=store,
                adapter=adapter,
                mock_client=client,
                mock_embed=mock_embed,
            )

        assert (
            await run_cli_async(
                [
                    "init-db",
                    "--preset",
                    "flash_effort_split",
                    "--embedding-dim",
                    str(INTEGRATION_DIM),
                ],
                store_factory=store_factory,
            )
            == 0
        )
        capsys.readouterr()
        assert (
            await run_cli_async(
                [
                    "start",
                    "--preset",
                    "flash_effort_split",
                    "--repo",
                    str(repo),
                    "--prompt",
                    "Fix calc.py",
                    "--verify-cmd",
                    pytest_cmd,
                    "--protect",
                    "tests/*",
                    "--json",
                ],
                store_factory=store_factory,
                orchestrator_factory=orch_factory,
            )
            == 0
        )
        start_payload = json.loads(capsys.readouterr().out)
        sid_str = start_payload["session_id"]
        assert start_payload["solved"] is True

        assert (
            await run_cli_async(
                ["status", sid_str, "--json"],
                store_factory=store_factory,
            )
            == 0
        )
        status_payload = json.loads(capsys.readouterr().out)
        assert status_payload["session_id"] == sid_str

        assert (
            await run_cli_async(
                ["pause", sid_str],
                store_factory=store_factory,
            )
            == 0
        )
        assert (
            await run_cli_async(
                ["hint", sid_str, "Keep diff minimal"],
                store_factory=store_factory,
            )
            == 0
        )
        nodes = await store.list_session_nodes(UUID(sid_str))
        non_root = [n for n in nodes if n.parent_id is not None]
        assert (
            await run_cli_async(
                ["prune", sid_str, str(non_root[0].node_id)],
                store_factory=store_factory,
            )
            == 0
        )
        capsys.readouterr()

        assert (
            await run_cli_async(
                ["resume", sid_str, "--add-budget", "0.5", "--widen", "--json"],
                store_factory=store_factory,
                orchestrator_factory=orch_factory,
            )
            == 0
        )
        resume_payload = json.loads(capsys.readouterr().out)
        assert resume_payload["session_id"] == sid_str

        # Dual-regime BenchmarkHarness check.
        tasks = [
            TaskSpec(task_id="h-1", domain="code_git", prompt="Task 1"),
            TaskSpec(task_id="h-2", domain="code_git", prompt="Task 2"),
        ]

        def runner(t: TaskSpec, kind: BaselineKind) -> RunResult:
            return RunResult(
                session_id=uuid4(),
                task_id=t.task_id,
                solved=(t.task_id == "h-1"),
                oracle_solved=True,
                stop_reason="solved" if t.task_id == "h-1" else "paused_stagnation",
                best_node=None,
                total_nodes=3,
                total_tokens=500,
                thought_tokens=100,
                total_usd=0.02 if kind == BaselineKind.SMARTLLM_HYBRID else 0.01,
                active_compute_seconds=2.5,
            )

        harness = BenchmarkHarness(task_runner=runner)
        api_sum = await harness.evaluate_suite(
            tasks, BaselineKind.SMARTLLM_HYBRID, mode=EconomicMode.METERED_API
        )
        local_sum = await harness.evaluate_suite(
            tasks, BaselineKind.SINGLE_WORKER, mode=EconomicMode.OVERNIGHT_LOCAL
        )
        assert api_sum.oracle_pass_at_tree == pytest.approx(1.0)
        assert api_sum.selected_pass_at_1 == pytest.approx(0.5)
        assert api_sum.circuit_breaker_trips == 1
        assert local_sum.mode == EconomicMode.OVERNIGHT_LOCAL
        assert local_sum.oracle_pass_at_tree == pytest.approx(1.0)
        assert local_sum.selected_pass_at_1 == pytest.approx(0.5)
    finally:
        await store.close()


def test_domain_isolation_ast_check_part2() -> None:
    """Invariant #1: smartllm/memory/, smartllm/core/, and smartllm/verifiers/ stay domain-clean."""
    forbidden = {"subprocess", "git", "docker", "pytest"}
    repo_root = Path(__file__).resolve().parents[1]
    target_dirs = [
        repo_root / "smartllm" / "memory",
        repo_root / "smartllm" / "core",
        repo_root / "smartllm" / "verifiers",
    ]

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


async def test_protected_path_violator_only_zero_reward_and_score(
    part2_dsn: str,
) -> None:
    """F1 regression: all-violator iteration gives reward=0.0 and breaker best_score=0.0."""

    class _ViolatorOnlyAdapter:
        def __init__(self) -> None:
            self._n = 0

        @property
        def domain_name(self) -> str:
            return "code_git"

        @property
        def has_deterministic_tier0(self) -> bool:
            return True

        async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
            return StateRef(ref_id="base-state", domain="code_git")

        async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
            self._n += 1
            return StateRef(ref_id=f"violator-{self._n}", domain="code_git")

        async def verify_deterministic(
            self, env: EnvHandle, state: StateRef
        ) -> GroundingSignal:
            return GroundingSignal(
                passed_all=True,
                stage_reached=VerificationStage.TESTS_PASSED,
                deterministic_score=1.0,
                passed_checks=1,
                total_checks=1,
                error_signature="",
                protected_path_violation=True,
            )

        async def render_for_critic(
            self, parent: StateRef, child: StateRef, signal: GroundingSignal
        ) -> str:
            return "diff --git a/tests/test_calc.py b/tests/test_calc.py"

        async def isolate_env(self, state_ref: StateRef) -> EnvHandle:
            return EnvHandle(
                env_id=f"env-{state_ref.ref_id}",
                state_ref=state_ref,
                workdir="",
            )

        async def run_probe(
            self, env: EnvHandle, state_ref: StateRef, probe: ProbeInput
        ) -> ProbeResult:
            return ProbeResult(
                probe_id=probe.probe_id,
                candidate_node_id=uuid4(),
                exit_code=0,
                stdout="",
                stderr="",
            )

        async def release_env(self, env: EnvHandle) -> None:
            return None

    task = TaskSpec(
        task_id="f1-violator-only",
        domain="code_git",
        prompt="Fix calc.py without touching tests",
        repo_path="/nonexistent",
        base_ref="HEAD",
        verify_commands=("pytest -q",),
        protected_paths=("tests/*",),
    )

    cfg = preset_config("flash_effort_split")
    cfg = cfg.model_copy(
        update={
            "session": cfg.session.model_copy(
                update={
                    "stagnation_window_k": 5,
                    "max_iterations": 1,
                    "max_usd_budget": 1.0,
                }
            )
        }
    )

    store = PostgresSearchStore(part2_dsn, embedding_dim=INTEGRATION_DIM)
    await store.open()
    try:
        await store.init_schema(embedding_dim=INTEGRATION_DIM)

        def responder(req: ModelRequest, attempt: int) -> str:
            if req.role == Role.PLANNER:
                return '{"difficulty": "easy", "branch_width": 1}'
            return "```diff\n--- a/tests/test_calc.py\n+++ b/tests/test_calc.py\n```"

        adapter: Any = _ViolatorOnlyAdapter()
        orch = _build_live_orchestrator(
            cfg=cfg,
            store=store,
            adapter=adapter,
            mock_client=MockModelClient(responder=responder),
            mock_embed=MockEmbeddingClient(dim=INTEGRATION_DIM),
        )
        res = await orch.run(task)
        assert res.solved is False

        events = await store.list_events(res.session_id)
        iter_events = [e for e in events if e.event_type == "iteration.completed"]
        assert len(iter_events) == 1
        assert iter_events[0].payload["reward"] == 0.0
        assert iter_events[0].payload["best_score"] == 0.0
        assert iter_events[0].payload["best_stage"] == "patch_failed"
    finally:
        await store.close()
