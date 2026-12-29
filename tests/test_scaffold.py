"""Baseline smoke tests verifying frozen contracts and Part 1-3 stubs import cleanly."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from smartllm.adapters import CodeGitAdapter
from smartllm.core import ABMCTSSelector, TreeAction
from smartllm.memory import PostgresSearchStore, SessionCaps
from smartllm.providers import (
    EmbeddingTask,
    GoogleGenAIModelClient,
    ModelPricing,
    ModelRequest,
    OpenAICompatModelClient,
)
from smartllm.types import (
    EffortLevel,
    GroundingSignal,
    NodePosterior,
    Role,
    RoleSlot,
    SearchNode,
    StateRef,
    VerificationStage,
)
from tests.fakes import MockEmbeddingClient, MockModelClient


def test_separated_gen_and_cont_posteriors() -> None:
    post = NodePosterior(node_id=uuid4())
    post.update_gen(1.0)
    post.update_cont(0.0)
    assert post.gen_mean > 0.5
    assert post.cont_mean < 0.5
    assert post.gen_pulls == 1
    assert post.cont_pulls == 1


def test_grounding_signal_rank_key_and_pricing() -> None:
    clean = GroundingSignal(
        passed_all=True,
        stage_reached=VerificationStage.TESTS_PASSED,
        deterministic_score=1.0,
        passed_checks=4,
        total_checks=4,
        diff_lines=5,
    )
    hack = GroundingSignal(
        passed_all=True,
        stage_reached=VerificationStage.TESTS_PASSED,
        deterministic_score=1.0,
        passed_checks=4,
        total_checks=4,
        protected_path_violation=True,
    )
    assert clean.rank_key() > hack.rank_key()

    pricing = ModelPricing(
        input_per_1m_usd=1.0,
        output_per_1m_usd=4.0,
        thought_per_1m_usd=4.0,
        cached_input_per_1m_usd=0.25,
    )
    usd = pricing.estimate_usd(
        input_tokens=1_000_000,
        output_tokens=500_000,
        thought_tokens=250_000,
        cached_tokens=500_000,
    )
    assert abs(usd - (0.5 + 0.125 + 2.0 + 1.0)) < 1e-9


def test_fakes_and_stubs_instantiate() -> None:
    session_id = uuid4()
    root = SearchNode(session_id=session_id, state_ref=StateRef(ref_id="abc", domain="code_git"))
    selector = ABMCTSSelector()
    decision = selector.select(
        root_id=root.node_id,
        nodes={root.node_id: root},
        posteriors={root.node_id: NodePosterior(node_id=root.node_id)},
        children_by_parent={},
    )
    assert decision.action == TreeAction.GEN
    assert PostgresSearchStore("postgresql://smartllm:smartllm@localhost:5432/smartllm")
    assert OpenAICompatModelClient(base_url="http://localhost:11434/v1")
    assert GoogleGenAIModelClient()
    assert CodeGitAdapter().has_deterministic_tier0 is True
    assert SessionCaps().stagnation_window_k == 3

    mock_client = MockModelClient()
    req = ModelRequest(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        model="mock-fast",
        prompt="fix bug",
        shared_prefix="shared repo context",
        effort=EffortLevel.LOW,
    )
    resp = asyncio.run(mock_client.generate(req))
    assert resp.usage.thought_tokens > 0
    assert resp.usage.cached_tokens > 0

    embed = MockEmbeddingClient(dim=8)
    vec = asyncio.run(embed.embed("deadlock in worker lock", EmbeddingTask.DOCUMENT))
    assert len(vec) == 8
