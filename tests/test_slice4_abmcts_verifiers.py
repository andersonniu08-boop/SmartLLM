"""Blind Gate 4 tests for Slice 4: AB-MCTS selector and Tier 0/1/2 verifiers."""

from __future__ import annotations

import json
import math
import random
from uuid import UUID, uuid4

import pytest

from smartllm.config import preset_config
from smartllm.core.ab_mcts import ABMCTSSelector, SelectionDecision, TreeAction
from smartllm.core.budget import BudgetController
from smartllm.core.router import EffortRouter
from smartllm.memory.models import SessionCaps
from smartllm.providers.base import ModelClient, ModelRequest
from smartllm.types import (
    ActionOrigin,
    EconomicMode,
    EnvHandle,
    GroundingSignal,
    ModelOutput,
    NodePosterior,
    NodeStatus,
    ProbeEvidence,
    ProbeInput,
    ProbeResult,
    Role,
    RoleSlot,
    RubricCriterion,
    SearchNode,
    StateRef,
    TaskSpec,
    VerificationStage,
)
from smartllm.verifiers.tier0 import Tier0Ranker
from smartllm.verifiers.tier1_probe import ProbeVerifier
from smartllm.verifiers.tier2_genrm import ArbiterDecision, GenRMArbiter
from tests.fakes import MockModelClient


def _make_node(
    session_id: UUID | None = None,
    *,
    parent_id: UUID | None = None,
    depth: int = 0,
    status: NodeStatus = NodeStatus.OPEN,
    stagnation_count: int = 0,
    grounding: GroundingSignal | None = None,
    hypothesis: str = "fix bug",
    strategy_tag: str = "default",
    distilled_summary: str = "",
) -> SearchNode:
    return SearchNode(
        session_id=session_id or uuid4(),
        parent_id=parent_id,
        depth=depth,
        state_ref=StateRef(ref_id=f"sha-{uuid4().hex[:8]}", domain="code_git"),
        hypothesis=hypothesis,
        strategy_tag=strategy_tag,
        action_origin=ActionOrigin.ROOT if parent_id is None else ActionOrigin.GEN,
        status=status,
        stagnation_count=stagnation_count,
        distilled_summary=distilled_summary,
        grounding=grounding,
    )


def _make_signal(
    *,
    passed_all: bool = False,
    stage: VerificationStage = VerificationStage.TESTS_FAILED,
    score: float = 0.5,
    passed_checks: int = 1,
    total_checks: int = 2,
    diff_lines: int = 5,
    error_signature: str = "",
    error_excerpt: str = "",
    protected_path_violation: bool = False,
) -> GroundingSignal:
    return GroundingSignal(
        passed_all=passed_all,
        stage_reached=stage,
        deterministic_score=score,
        passed_checks=passed_checks,
        total_checks=total_checks,
        diff_lines=diff_lines,
        error_signature=error_signature,
        error_excerpt=error_excerpt,
        protected_path_violation=protected_path_violation,
    )


def _make_router(
    mock_client: MockModelClient,
    *,
    mode: EconomicMode = EconomicMode.METERED_API,
) -> EffortRouter:
    cfg = preset_config("flash_effort_split")
    caps = SessionCaps(max_usd_budget=5.0, max_total_tokens=500_000)
    budget = BudgetController(caps, mode=mode)
    clients: dict[RoleSlot, ModelClient] = {slot: mock_client for slot in RoleSlot}
    return EffortRouter(cfg, clients=clients, budget_controller=budget)


class _FakeProbeAdapter:
    """In-memory DomainAdapter fake tracking isolate/release calls and probe outputs."""

    def __init__(
        self,
        *,
        results_by_ref: dict[str, dict[str, tuple[int, str, str, bool]]] | None = None,
        fail_probe_on_ref: str | None = None,
    ) -> None:
        self._results_by_ref = results_by_ref or {}
        self._fail_probe_on_ref = fail_probe_on_ref
        self.isolated_refs: list[str] = []
        self.released_env_ids: list[str] = []
        self.active_envs: set[str] = set()

    @property
    def domain_name(self) -> str:
        return "code_git"

    @property
    def has_deterministic_tier0(self) -> bool:
        return True

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
        return StateRef(ref_id="root", domain="code_git")

    async def isolate_env(self, state: StateRef) -> EnvHandle:
        env_id = f"env-{state.ref_id}-{len(self.isolated_refs)}"
        self.isolated_refs.append(state.ref_id)
        self.active_envs.add(env_id)
        return EnvHandle(env_id=env_id, workdir=f"/tmp/{env_id}", state_ref=state)

    async def release_env(self, env: EnvHandle) -> None:
        self.released_env_ids.append(env.env_id)
        self.active_envs.discard(env.env_id)

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
        return env.state_ref

    async def verify_deterministic(self, env: EnvHandle, state: StateRef) -> GroundingSignal:
        return _make_signal(passed_all=True, stage=VerificationStage.TESTS_PASSED, score=1.0)

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult:
        if self._fail_probe_on_ref and state.ref_id == self._fail_probe_on_ref:
            raise RuntimeError("Simulated probe execution crash")
        per_probe = self._results_by_ref.get(state.ref_id, {})
        exit_code, stdout, stderr, timed_out = per_probe.get(
            probe.probe_id, (0, "ok\n", "", False)
        )
        return ProbeResult(
            probe_id=probe.probe_id,
            candidate_node_id=uuid4(),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
        )

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str:
        return f"diff {parent.ref_id}->{child.ref_id} score={signal.deterministic_score}"


# ---------------------------------------------------------------------------
# 1. ABMCTSSelector
# ---------------------------------------------------------------------------


def test_abmcts_pruning_threshold_and_status_filtering() -> None:
    selector = ABMCTSSelector(stagnation_prune_threshold=3)
    sid = uuid4()

    open_below = _make_node(sid, status=NodeStatus.OPEN, stagnation_count=2)
    open_at = _make_node(sid, status=NodeStatus.OPEN, stagnation_count=3)
    open_above = _make_node(sid, status=NodeStatus.OPEN, stagnation_count=5)
    already_pruned = _make_node(sid, status=NodeStatus.PRUNED, stagnation_count=10)
    dead_end = _make_node(sid, status=NodeStatus.DEAD_END, stagnation_count=10)
    verified = _make_node(sid, status=NodeStatus.VERIFIED, stagnation_count=10)

    assert selector.should_prune(open_below) is False
    assert selector.should_prune(open_at) is True
    assert selector.should_prune(open_above) is True
    assert selector.should_prune(already_pruned) is False
    assert selector.should_prune(dead_end) is False
    assert selector.should_prune(verified) is False

    prune_ids = selector.prune_candidates(
        [open_below, open_at, open_above, already_pruned, dead_end, verified]
    )
    assert set(prune_ids) == {open_at.node_id, open_above.node_id}


def test_abmcts_select_edge_cases_and_gen_vs_cont_routing() -> None:
    selector = ABMCTSSelector(rng=random.Random(42))
    sid = uuid4()
    root = _make_node(sid, status=NodeStatus.OPEN)

    # Missing root_id raises KeyError.
    with pytest.raises(KeyError):
        selector.select(
            root_id=uuid4(),
            nodes={root.node_id: root},
            posteriors={},
            children_by_parent={},
        )

    # Root with only non-OPEN children skips them and chooses GEN at root.
    pruned_child = _make_node(sid, parent_id=root.node_id, depth=1, status=NodeStatus.PRUNED)
    dead_child = _make_node(sid, parent_id=root.node_id, depth=1, status=NodeStatus.DEAD_END)
    verified_child = _make_node(sid, parent_id=root.node_id, depth=1, status=NodeStatus.VERIFIED)
    nodes_non_open = {
        n.node_id: n for n in (root, pruned_child, dead_child, verified_child)
    }
    posteriors_non_open = {nid: NodePosterior(node_id=nid) for nid in nodes_non_open}
    children_non_open = {
        root.node_id: [pruned_child.node_id, dead_child.node_id, verified_child.node_id]
    }
    dec_skip = selector.select(
        root_id=root.node_id,
        nodes=nodes_non_open,
        posteriors=posteriors_non_open,
        children_by_parent=children_non_open,
    )
    assert isinstance(dec_skip, SelectionDecision)
    assert dec_skip.action == TreeAction.GEN
    assert dec_skip.target_node_id == root.node_id
    assert dec_skip.path == (root.node_id,)
    assert math.isfinite(dec_skip.sampled_score)

    # Strong CONT child beats weak GEN root -> descends to CONT on open leaf.
    open_child = _make_node(sid, parent_id=root.node_id, depth=1, status=NodeStatus.OPEN)
    open_grandchild = _make_node(
        sid, parent_id=open_child.node_id, depth=2, status=NodeStatus.OPEN
    )
    nodes = {
        root.node_id: root,
        pruned_child.node_id: pruned_child,
        open_child.node_id: open_child,
        open_grandchild.node_id: open_grandchild,
    }
    posteriors = {
        root.node_id: NodePosterior(
            node_id=root.node_id, gen_alpha=1.0, gen_beta=200.0
        ),
        pruned_child.node_id: NodePosterior(
            node_id=pruned_child.node_id, cont_alpha=500.0, cont_beta=1.0
        ),
        open_child.node_id: NodePosterior(
            node_id=open_child.node_id,
            gen_alpha=1.0,
            gen_beta=200.0,
            cont_alpha=200.0,
            cont_beta=1.0,
        ),
        open_grandchild.node_id: NodePosterior(
            node_id=open_grandchild.node_id,
            gen_alpha=1.0,
            gen_beta=200.0,
            cont_alpha=200.0,
            cont_beta=1.0,
        ),
    }
    children_by_parent = {
        root.node_id: [pruned_child.node_id, open_child.node_id],
        open_child.node_id: [open_grandchild.node_id],
    }
    dec_cont = selector.select(
        root_id=root.node_id,
        nodes=nodes,
        posteriors=posteriors,
        children_by_parent=children_by_parent,
    )
    assert dec_cont.action == TreeAction.CONT
    assert dec_cont.target_node_id == open_grandchild.node_id
    assert dec_cont.path == (root.node_id, open_child.node_id, open_grandchild.node_id)

    # Strong GEN root beats weak CONT children -> chooses GEN at root.
    posteriors[root.node_id] = NodePosterior(
        node_id=root.node_id, gen_alpha=200.0, gen_beta=1.0
    )
    posteriors[open_child.node_id] = NodePosterior(
        node_id=open_child.node_id, cont_alpha=1.0, cont_beta=200.0
    )
    dec_gen = selector.select(
        root_id=root.node_id,
        nodes=nodes,
        posteriors=posteriors,
        children_by_parent=children_by_parent,
    )
    assert dec_gen.action == TreeAction.GEN
    assert dec_gen.target_node_id == root.node_id
    assert dec_gen.path == (root.node_id,)


def test_abmcts_backpropagate_path_attribution_clamping_and_errors() -> None:
    selector = ABMCTSSelector()
    root_id, mid_id, leaf_id = uuid4(), uuid4(), uuid4()

    # Empty path returns [] without mutating posteriors.
    empty_post: dict[UUID, NodePosterior] = {}
    assert selector.backpropagate_path([], TreeAction.GEN, 0.8, empty_post) == []
    assert empty_post == {}

    # Non-finite rewards raise ValueError without mutating posteriors.
    clean_post = {root_id: NodePosterior(node_id=root_id)}
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            selector.backpropagate_path([root_id], TreeAction.GEN, bad, clean_post)
    assert clean_post[root_id].gen_pulls == 0
    assert clean_post[root_id].cont_pulls == 0

    # GEN on [root, mid, leaf]: updates GEN on leaf (path[-1]) and CONT on ancestors.
    # Also tests missing posterior creation and reward clamping (> 1.0 -> 1.0).
    gen_posts: dict[UUID, NodePosterior] = {}
    updates_gen = selector.backpropagate_path(
        [root_id, mid_id, leaf_id], TreeAction.GEN, 1.75, gen_posts
    )
    assert dict(updates_gen) == {root_id: "cont", mid_id: "cont", leaf_id: "gen"}
    assert gen_posts[leaf_id].gen_pulls == 1
    assert gen_posts[leaf_id].gen_alpha == pytest.approx(2.0)
    assert gen_posts[leaf_id].gen_beta == pytest.approx(1.0)
    assert gen_posts[leaf_id].cont_pulls == 0
    for ancestor in (root_id, mid_id):
        assert gen_posts[ancestor].cont_pulls == 1
        assert gen_posts[ancestor].cont_alpha == pytest.approx(2.0)
        assert gen_posts[ancestor].gen_pulls == 0

    # Single-node path: GEN updates gen on root; CONT updates cont on root.
    single_gen: dict[UUID, NodePosterior] = {}
    assert selector.backpropagate_path([root_id], TreeAction.GEN, 0.5, single_gen) == [
        (root_id, "gen")
    ]
    assert single_gen[root_id].gen_pulls == 1
    assert single_gen[root_id].cont_pulls == 0

    single_cont: dict[UUID, NodePosterior] = {}
    assert selector.backpropagate_path([root_id], TreeAction.CONT, 0.5, single_cont) == [
        (root_id, "cont")
    ]
    assert single_cont[root_id].cont_pulls == 1
    assert single_cont[root_id].gen_pulls == 0

    # CONT on [root, mid, leaf]: updates CONT on all nodes, clamping < 0.0 -> 0.0.
    cont_posts: dict[UUID, NodePosterior] = {}
    updates_cont = selector.backpropagate_path(
        [root_id, mid_id, leaf_id], TreeAction.CONT, -0.5, cont_posts
    )
    assert dict(updates_cont) == {root_id: "cont", mid_id: "cont", leaf_id: "cont"}
    for nid in (root_id, mid_id, leaf_id):
        assert cont_posts[nid].cont_pulls == 1
        assert cont_posts[nid].cont_alpha == pytest.approx(1.0)
        assert cont_posts[nid].cont_beta == pytest.approx(2.0)
        assert cont_posts[nid].gen_pulls == 0


# ---------------------------------------------------------------------------
# 2. Tier0Ranker
# ---------------------------------------------------------------------------


def test_tier0_ranker_partition_top_k_and_deduplication() -> None:
    ranker = Tier0Ranker()
    sid = uuid4()

    assert ranker.partition_passing([]) == ([], [])
    assert ranker.top_k_for_critic([], k=3) == []
    assert ranker.deduplicate_by_error_signature([]) == []

    sig_pass_large = _make_signal(
        passed_all=True,
        stage=VerificationStage.TESTS_PASSED,
        score=1.0,
        passed_checks=4,
        total_checks=4,
        diff_lines=20,
    )
    pass_large_diff = _make_node(sid, grounding=sig_pass_large)

    sig_pass_small = _make_signal(
        passed_all=True,
        stage=VerificationStage.TESTS_PASSED,
        score=1.0,
        passed_checks=4,
        total_checks=4,
        diff_lines=3,
    )
    pass_small_diff = _make_node(sid, grounding=sig_pass_small)

    sig_hacker = _make_signal(
        passed_all=True,
        stage=VerificationStage.TESTS_PASSED,
        score=1.0,
        passed_checks=4,
        total_checks=4,
        diff_lines=1,
        protected_path_violation=True,
    )
    protected_hacker = _make_node(sid, grounding=sig_hacker)

    sig_fail_high = _make_signal(
        passed_all=False,
        stage=VerificationStage.TESTS_FAILED,
        score=0.75,
        passed_checks=3,
        total_checks=4,
        diff_lines=4,
        error_signature="sig_assert",
    )
    fail_high_dup = _make_node(sid, grounding=sig_fail_high)

    sig_fail_low = _make_signal(
        passed_all=False,
        stage=VerificationStage.TESTS_FAILED,
        score=0.50,
        passed_checks=1,
        total_checks=4,
        diff_lines=2,
        error_signature="sig_assert",
    )
    fail_low_dup = _make_node(sid, grounding=sig_fail_low)

    sig_empty_1 = _make_signal(
        passed_all=False,
        stage=VerificationStage.BUILD_FAILED,
        score=0.2,
        passed_checks=0,
        total_checks=4,
        diff_lines=2,
        error_signature="",
    )
    fail_empty_sig_1 = _make_node(sid, grounding=sig_empty_1)

    sig_empty_2 = _make_signal(
        passed_all=False,
        stage=VerificationStage.SYNTAX_FAILED,
        score=0.1,
        passed_checks=0,
        total_checks=4,
        diff_lines=1,
        error_signature="",
    )
    fail_empty_sig_2 = _make_node(sid, grounding=sig_empty_2)

    passing, failing = ranker.partition_passing(
        [
            (pass_large_diff, sig_pass_large),
            (protected_hacker, sig_hacker),
            (fail_low_dup, sig_fail_low),
            (pass_small_diff, sig_pass_small),
            (fail_high_dup, sig_fail_high),
            (fail_empty_sig_2, sig_empty_2),
            (fail_empty_sig_1, sig_empty_1),
        ]
    )
    assert [n.node_id for n, _ in passing] == [
        pass_small_diff.node_id,
        pass_large_diff.node_id,
    ]
    assert protected_hacker.node_id in [n.node_id for n, _ in failing]
    assert failing[-1][0].node_id == protected_hacker.node_id

    # top_k_for_critic excludes protected_path_violation and handles k <= 0.
    assert ranker.top_k_for_critic(failing, k=0) == []
    assert ranker.top_k_for_critic(failing, k=-2) == []
    top2 = ranker.top_k_for_critic(failing, k=2)
    assert [n.node_id for n, _ in top2] == [fail_high_dup.node_id, fail_low_dup.node_id]
    top_all = ranker.top_k_for_critic(failing, k=10)
    assert protected_hacker.node_id not in [n.node_id for n, _ in top_all]
    assert len(top_all) == 4

    # deduplicate_by_error_signature keeps highest-ranked per non-empty signature
    # and preserves all empty-signature candidates.
    deduped = ranker.deduplicate_by_error_signature(failing)
    dedup_ids = [n.node_id for n, _ in deduped]
    assert fail_high_dup.node_id in dedup_ids
    assert fail_low_dup.node_id not in dedup_ids
    assert fail_empty_sig_1.node_id in dedup_ids
    assert fail_empty_sig_2.node_id in dedup_ids


# ---------------------------------------------------------------------------
# 3. ProbeVerifier (Tier 1)
# ---------------------------------------------------------------------------


async def test_probe_verifier_guards_parsing_divergence_and_env_cleanup() -> None:
    sid = uuid4()
    c1 = _make_node(sid, hypothesis="handle empty input")
    c2 = _make_node(sid, hypothesis="handle negative numbers")

    # Guard: max_probes <= 0 or < 2 candidates makes 0 model calls.
    zero_call_client = MockModelClient()
    pv_guard = ProbeVerifier(_make_router(zero_call_client), _FakeProbeAdapter())
    assert await pv_guard.synthesize_probes("fix bug", [c1, c2], max_probes=0) == []
    assert await pv_guard.synthesize_probes("fix bug", [c1], max_probes=3) == []
    assert await pv_guard.synthesize_probes("fix bug", [], max_probes=3) == []
    assert len(zero_call_client.calls) == 0

    # Fenced JSON response + truncation to max_probes=2.
    fenced_payload = (
        "Here are distinguishing probes:\n"
        "```json\n"
        "[\n"
        '  {"probe_id": "p1", "description": "empty", "payload": "assert f([]) == 0"},\n'
        '  {"probe_id": "p2", "description": "neg", "payload": "assert f([-1]) == 1"},\n'
        '  {"probe_id": "p3", "description": "extra", "payload": "assert f([9]) == 9"}\n'
        "]\n"
        "```\n"
    )
    probe_client = MockModelClient(responder=lambda req, att: fenced_payload)
    adapter = _FakeProbeAdapter(
        results_by_ref={
            c1.state_ref.ref_id: {
                "p1": (0, "ok  \n", "", False),
                "p2": (0, "1\n", "", False),
            },
            c2.state_ref.ref_id: {
                "p1": (0, "ok\n", "", False),  # Whitespace only -> NOT divergent
                "p2": (1, "", "AssertionError", False),  # Divergent!
            },
        }
    )
    pv = ProbeVerifier(_make_router(probe_client), adapter)
    evidence = await pv.gather_evidence(
        "fix f()",
        [c1, c2],
        max_probes=2,
        shared_prefix="STABLE_TASK_PREFIX",
    )
    assert len(probe_client.calls) == 1
    assert probe_client.calls[0].request.role == Role.PROBE_SYNTHESIZER
    assert probe_client.calls[0].request.shared_prefix == "STABLE_TASK_PREFIX"
    assert len(pv.last_usage) == 1
    assert len(evidence) == 2
    assert isinstance(evidence[0], ProbeEvidence)
    assert [e.probe.probe_id for e in evidence] == ["p1", "p2"]
    assert evidence[0].outputs_diverge is False
    assert evidence[1].outputs_diverge is True
    assert len(evidence[0].results) == 2
    assert len(evidence[1].results) == 2
    for ev in evidence:
        assert [r.candidate_node_id for r in ev.results] == [c1.node_id, c2.node_id]
    # All isolated environments released.
    assert len(adapter.isolated_refs) == 2
    assert len(adapter.released_env_ids) == 2
    assert adapter.active_envs == set()

    # Raw (unfenced) JSON with command/expected_behavior and stderr/timed_out divergence.
    raw_json = json.dumps(
        [
            {
                "probe_id": "raw-stderr",
                "description": "stderr check",
                "payload": "assert True",
                "command": "pytest -q",
                "expected_behavior": "empty stderr",
            },
            {
                "probe_id": "raw-timeout",
                "description": "timeout check",
                "payload": "assert True",
            },
        ]
    )
    raw_client = MockModelClient(responder=lambda req, att: raw_json)
    raw_adapter = _FakeProbeAdapter(
        results_by_ref={
            c1.state_ref.ref_id: {
                "raw-stderr": (0, "ok", "", False),
                "raw-timeout": (0, "ok", "", False),
            },
            c2.state_ref.ref_id: {
                "raw-stderr": (0, "ok", "DeprecationWarning", False),
                "raw-timeout": (0, "ok", "", True),
            },
        }
    )
    pv_raw = ProbeVerifier(_make_router(raw_client), raw_adapter)
    raw_ev = await pv_raw.gather_evidence("fix f()", [c1, c2], max_probes=3)
    assert len(raw_ev) == 2
    assert raw_ev[0].probe.command == "pytest -q"
    assert raw_ev[0].probe.expected_behavior == "empty stderr"
    assert raw_ev[0].outputs_diverge is True
    assert raw_ev[1].outputs_diverge is True

    # Malformed JSON falls back gracefully to [].
    bad_client = MockModelClient(responder=lambda req, att: "not valid json at all {{{")
    pv_bad = ProbeVerifier(_make_router(bad_client), adapter)
    assert await pv_bad.gather_evidence("fix f()", [c1, c2]) == []

    # Exception inside adapter.run_probe still releases env via try/finally.
    crashing_adapter = _FakeProbeAdapter(fail_probe_on_ref=c2.state_ref.ref_id)
    pv_crash = ProbeVerifier(_make_router(probe_client), crashing_adapter)
    with pytest.raises(RuntimeError, match="Simulated probe execution crash"):
        await pv_crash.gather_evidence("fix f()", [c1, c2], max_probes=1)
    assert len(crashing_adapter.isolated_refs) == 2
    assert len(crashing_adapter.released_env_ids) == 2
    assert crashing_adapter.active_envs == set()


# ---------------------------------------------------------------------------
# 4. GenRMArbiter (Tier 2)
# ---------------------------------------------------------------------------


async def test_genrm_arbiter_tournament_rejection_and_fallbacks() -> None:
    sid = uuid4()
    pass_sig = _make_signal(passed_all=True, stage=VerificationStage.TESTS_PASSED, score=1.0)
    c1 = _make_node(sid, hypothesis="general fix", grounding=pass_sig)
    c2 = _make_node(sid, hypothesis="hardcoded answer", grounding=pass_sig)
    c3 = _make_node(sid, hypothesis="clean recursive fix", grounding=pass_sig)
    c4 = _make_node(sid, hypothesis="alternative iterative fix", grounding=pass_sig)
    c5 = _make_node(sid, hypothesis="edge case aware fix", grounding=pass_sig)

    # Empty candidates -> no model calls, accepted=False.
    idle_client = MockModelClient()
    arb_empty = GenRMArbiter(_make_router(idle_client))
    empty_dec = await arb_empty.audit_passing_candidates("task", [])
    assert isinstance(empty_dec, ArbiterDecision)
    assert empty_dec.selected_node_id is None
    assert empty_dec.accepted is False
    assert empty_dec.reward_scores == {}
    assert len(idle_client.calls) == 0

    # Multi-round tournament: 5 candidates with group_size=2 requires >1 round.
    # Final round returns scores with out-of-range + non-finite values and rubric/probe context.
    def tournament_responder(req: ModelRequest, attempt: int) -> str:
        for cand in (c5, c3, c1):
            if str(cand.node_id) in req.prompt:
                return json.dumps(
                    {
                        "selected_node_id": str(cand.node_id),
                        "accepted": True,
                        "rationale": f"Selected {cand.hypothesis}",
                        "scores": {
                            str(cand.node_id): 1.4,  # Clamped to 1.0
                            str(c2.node_id): -0.5,  # Clamped to 0.0
                            str(c4.node_id): "not_a_num",
                        },
                    }
                )
        return "{}"

    tourn_client = MockModelClient(responder=tournament_responder)
    arb = GenRMArbiter(_make_router(tourn_client), group_size=2)
    probe_ev = ProbeEvidence(
        probe=ProbeInput(probe_id="p1", description="edge", payload="assert f(0)==0"),
        results=(
            ProbeResult(
                probe_id="p1",
                candidate_node_id=c1.node_id,
                exit_code=0,
                stdout="0",
                stderr="",
            ),
        ),
        outputs_diverge=True,
    )
    rubric = (
        RubricCriterion(criterion_id="r1", description="No hardcoded test answers"),
    )
    dec = await arb.audit_passing_candidates(
        "Solve problem",
        [
            (c1, pass_sig, "diff c1"),
            (c2, pass_sig, "diff c2"),
            (c3, pass_sig, "diff c3"),
            (c4, pass_sig, "diff c4"),
            (c5, pass_sig, "diff c5"),
        ],
        probe_evidence=[probe_ev],
        rubric_criteria=rubric,
        shared_prefix="SHARED_PREFIX",
    )
    assert dec.accepted is True
    assert dec.selected_node_id is not None
    assert len(tourn_client.calls) >= 3  # Multiple tournament rounds
    assert len(dec.usage_records) == len(tourn_client.calls)
    assert all(req.request.role == Role.CRITIC for req in tourn_client.calls)
    assert any("No hardcoded test answers" in c.request.prompt for c in tourn_client.calls)
    assert any("p1" in c.request.prompt for c in tourn_client.calls)
    for score in dec.reward_scores.values():
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0

    # Reward-hacking rejection: Tier 0 passed, but Critic returns accepted=False.
    reject_client = MockModelClient(
        responder=lambda req, att: json.dumps(
            {
                "selected_node_id": str(c2.node_id),
                "accepted": False,
                "rationale": "Candidate hardcodes expected test output",
                "scores": {str(c2.node_id): 0.0},
            }
        )
    )
    arb_reject = GenRMArbiter(_make_router(reject_client), group_size=4)
    rej_dec = await arb_reject.audit_passing_candidates(
        "Solve problem", [(c2, pass_sig, "diff c2")]
    )
    assert rej_dec.accepted is False

    # Unparseable JSON fallback -> selects first Tier 0 ranked candidate with
    # accepted=True and score=1.0.
    broken_client = MockModelClient(responder=lambda req, att: "<<<NOT JSON>>>")
    arb_fallback = GenRMArbiter(_make_router(broken_client), group_size=4)
    fb_dec = await arb_fallback.audit_passing_candidates(
        "Solve problem",
        [(c1, pass_sig, "diff c1"), (c2, pass_sig, "diff c2")],
    )
    assert fb_dec.accepted is True
    assert fb_dec.selected_node_id == c1.node_id
    assert fb_dec.reward_scores[c1.node_id] == pytest.approx(1.0)


async def test_genrm_arbiter_score_partial_failures_and_defaults() -> None:
    sid = uuid4()
    sig1 = _make_signal(
        passed_all=False,
        stage=VerificationStage.TESTS_FAILED,
        score=0.675,
        error_signature="sig_sub",
        error_excerpt="AssertionError in test_sub",
    )
    f1 = _make_node(sid, hypothesis="partial 1", grounding=sig1)
    sig2 = _make_signal(
        passed_all=False,
        stage=VerificationStage.TYPECHECK_FAILED,
        score=0.35,
        error_signature="sig_type",
        error_excerpt="Incompatible return type",
    )
    f2 = _make_node(sid, hypothesis="partial 2", grounding=sig2)

    idle_client = MockModelClient()
    empty_dec = await GenRMArbiter(_make_router(idle_client)).score_partial_failures("t", [])
    assert empty_dec.accepted is False
    assert len(idle_client.calls) == 0

    # Critic scores f1 explicitly (clamped from 1.2 -> 1.0) and omits f2 -> f2 defaults to 0.35.
    partial_resp = json.dumps(
        {
            "selected_node_id": str(f1.node_id),
            "accepted": False,
            "rationale": "f1 passes more tests",
            "scores": {str(f1.node_id): 1.2},
            "lessons": [
                {
                    "node_id": str(f1.node_id),
                    "hypothesis": f1.hypothesis,
                    "error_signature": "sig_sub",
                    "root_cause_lesson": "sub() returns a + b instead of a - b",
                }
            ],
        }
    )
    client = MockModelClient(responder=lambda req, att: partial_resp)
    arb = GenRMArbiter(_make_router(client))
    dec = await arb.score_partial_failures(
        "Fix calc",
        [(f1, sig1, "diff f1"), (f2, sig2, "diff f2")],
    )
    assert dec.accepted is False
    assert dec.reward_scores[f1.node_id] == pytest.approx(1.0)
    assert dec.reward_scores[f2.node_id] == pytest.approx(0.35)
    assert len(dec.extracted_lessons) >= 1
    assert dec.extracted_lessons[0].session_id == sid
    assert dec.extracted_lessons[0].error_signature == "sig_sub"
    assert "a - b" in dec.extracted_lessons[0].root_cause_lesson
    assert len(dec.usage_records) == 1

    # Unparseable JSON on score_partial_failures still emits accepted=False and
    # deterministic scores.
    bad_client = MockModelClient(responder=lambda req, att: "garbled output")
    bad_dec = await GenRMArbiter(_make_router(bad_client)).score_partial_failures(
        "Fix calc",
        [(f1, sig1, "diff f1"), (f2, sig2, "diff f2")],
    )
    assert bad_dec.accepted is False
    assert bad_dec.reward_scores[f1.node_id] == pytest.approx(0.675)
    assert bad_dec.reward_scores[f2.node_id] == pytest.approx(0.35)
