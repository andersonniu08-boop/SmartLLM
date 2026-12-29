"""Smoke tests verifying scaffold imports, core contracts, AB-MCTS, Tier 0 ranking, and CLI."""

from __future__ import annotations

import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from smartllm.adapters import CodeGitAdapter
from smartllm.config import BudgetLimits, SmartLLMConfig
from smartllm.core import ABMCTSSelector, BudgetTracker, EffortRouter, Orchestrator, TreeAction
from smartllm.eval import BaselineKind, BenchmarkHarness, BenchmarkSummary
from smartllm.interface import JsonlEventSink
from smartllm.interface.cli import main as cli_main
from smartllm.memory import PostgresSearchStore
from smartllm.providers import GeminiEmbeddingClient, GeminiModelClient
from smartllm.providers.gemini import l2_normalize, resolve_gemini_thinking_level
from smartllm.types import (
    EffortLevel,
    GroundingSignal,
    NodePosterior,
    NodeStatus,
    Role,
    RunEvent,
    RunResult,
    SearchNode,
    StateRef,
    UsageRecord,
    VerificationStage,
)
from smartllm.verifiers import GenRMArbiter, ProbeVerifier, Tier0Ranker


class ScaffoldSmokeTests(unittest.TestCase):
    def test_separated_gen_and_cont_posteriors(self) -> None:
        node_id = uuid4()
        post = NodePosterior(node_id=node_id)
        post.update_gen(1.0)
        post.update_cont(0.0)
        self.assertGreater(post.gen_mean, 0.5)
        self.assertLess(post.cont_mean, 0.5)
        self.assertEqual(post.gen_pulls, 1)
        self.assertEqual(post.cont_pulls, 1)

    def test_ab_mcts_selects_gen_on_root_without_children(self) -> None:
        run_id = uuid4()
        root = SearchNode(run_id=run_id, state_ref=StateRef(ref_id="abc123", domain="code_git"))
        selector = ABMCTSSelector(rng=random.Random(42))
        decision = selector.select(
            root_id=root.node_id,
            nodes={root.node_id: root},
            posteriors={root.node_id: NodePosterior(node_id=root.node_id)},
            children_by_parent={},
        )
        self.assertEqual(decision.action, TreeAction.GEN)
        self.assertEqual(decision.target_node_id, root.node_id)

    def test_ab_mcts_prefers_high_cont_child_when_dominant(self) -> None:
        run_id = uuid4()
        root = SearchNode(run_id=run_id, state_ref=StateRef(ref_id="root", domain="code_git"))
        child = SearchNode(
            run_id=run_id,
            parent_id=root.node_id,
            depth=1,
            state_ref=StateRef(ref_id="child1", domain="code_git"),
        )
        root_post = NodePosterior(node_id=root.node_id, gen_alpha=1.0, gen_beta=20.0)
        child_post = NodePosterior(node_id=child.node_id, cont_alpha=20.0, cont_beta=1.0)
        selector = ABMCTSSelector(rng=random.Random(7))
        decision = selector.select(
            root_id=root.node_id,
            nodes={root.node_id: root, child.node_id: child},
            posteriors={root.node_id: root_post, child.node_id: child_post},
            children_by_parent={root.node_id: [child.node_id]},
        )
        self.assertEqual(decision.action, TreeAction.CONT)
        self.assertEqual(decision.target_node_id, child.node_id)

    def test_tier0_ranker_filters_protected_path_violations(self) -> None:
        run_id = uuid4()
        n_clean = SearchNode(run_id=run_id, state_ref=StateRef(ref_id="c1", domain="code_git"))
        n_hack = SearchNode(run_id=run_id, state_ref=StateRef(ref_id="c2", domain="code_git"))
        n_partial = SearchNode(run_id=run_id, state_ref=StateRef(ref_id="c3", domain="code_git"))

        s_clean = GroundingSignal(
            passed_all=True,
            stage_reached=VerificationStage.TESTS_PASSED,
            deterministic_score=1.0,
            passed_checks=5,
            total_checks=5,
            diff_lines=10,
        )
        s_hack = GroundingSignal(
            passed_all=True,
            stage_reached=VerificationStage.TESTS_PASSED,
            deterministic_score=1.0,
            passed_checks=5,
            total_checks=5,
            protected_path_violation=True,
        )
        s_partial = GroundingSignal(
            passed_all=False,
            stage_reached=VerificationStage.TESTS_FAILED,
            deterministic_score=0.6,
            passed_checks=3,
            total_checks=5,
        )

        passing, failing = Tier0Ranker.partition_passing(
            [(n_clean, s_clean), (n_hack, s_hack), (n_partial, s_partial)]
        )
        self.assertEqual([n.node_id for n, _ in passing], [n_clean.node_id])
        top_failing = Tier0Ranker.top_k_for_critic(failing, k=2)
        self.assertEqual([n.node_id for n, _ in top_failing], [n_partial.node_id])

    def test_budget_tracker_counts_thought_tokens(self) -> None:
        tracker = BudgetTracker(BudgetLimits(max_total_tokens=1000, max_usd_budget=1.0))
        tracker.record_usage(
            UsageRecord(
                role=Role.CRITIC,
                provider="gemini",
                model="gemini-helium",
                effort_level=EffortLevel.HIGH,
                input_tokens=200,
                output_tokens=100,
                thought_tokens=800,
                usd_cost=0.05,
            )
        )
        snap = tracker.snapshot()
        self.assertEqual(snap.total_tokens, 1100)
        self.assertEqual(snap.thought_tokens, 800)
        self.assertTrue(snap.exhausted)
        self.assertEqual(snap.stop_reason, "token_budget_exhausted")

    def test_gemini_helpers_and_l2_normalization(self) -> None:
        self.assertEqual(
            resolve_gemini_thinking_level("gemini-helium", EffortLevel.MINIMAL), "low"
        )
        self.assertEqual(
            resolve_gemini_thinking_level("gemini-3.5-flash-lite", EffortLevel.MINIMAL), "minimal"
        )
        vec = l2_normalize([3.0, 4.0])
        self.assertAlmostEqual(vec[0], 0.6)
        self.assertAlmostEqual(vec[1], 0.8)

    def test_benchmark_summary_diagnostic_split(self) -> None:
        run_id = uuid4()
        results = [
            RunResult(
                run_id=run_id,
                task_id="t1",
                solved=True,
                oracle_solved=True,
                stop_reason="solved",
                best_node=None,
                total_nodes=5,
                total_tokens=10_000,
                thought_tokens=4_000,
                total_usd=0.02,
                wall_clock_seconds=12.0,
            ),
            RunResult(
                run_id=uuid4(),
                task_id="t2",
                solved=False,
                oracle_solved=True,
                stop_reason="exhausted",
                best_node=None,
                total_nodes=8,
                total_tokens=20_000,
                thought_tokens=8_000,
                total_usd=0.04,
                wall_clock_seconds=24.0,
            ),
        ]
        summary = BenchmarkSummary.from_results(BaselineKind.SMARTLLM_HYBRID, results)
        self.assertAlmostEqual(summary.oracle_pass_at_tree, 1.0)
        self.assertAlmostEqual(summary.selected_pass_at_1, 0.5)

    def test_jsonl_event_sink_and_cli_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "events.jsonl"
            sink = JsonlEventSink(log_path)
            asyncio.run(sink.emit(RunEvent(run_id=uuid4(), event_type="run.started", payload={"k": 1})))
            line = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(line["event_type"], "run.started")
            self.assertEqual(line["payload"], {"k": 1})

        self.assertEqual(cli_main(["config"]), 0)

    def test_stub_wiring_instantiates_cleanly(self) -> None:
        cfg = SmartLLMConfig.from_env()
        client = GeminiModelClient(cfg.provider, cfg.concurrency)
        embeddings = GeminiEmbeddingClient(cfg.provider)
        router = EffortRouter(client, cfg.role_policies)
        store = PostgresSearchStore(cfg.database_url)
        adapter = CodeGitAdapter(cfg.worktree_root)
        orch = Orchestrator(
            config=cfg,
            store=store,
            failure_ledger=store,
            adapter=adapter,
            router=router,
            embeddings=embeddings,
            probe_verifier=ProbeVerifier(router, adapter),
            arbiter=GenRMArbiter(router),
        )
        self.assertIsNotNone(orch)
        self.assertIsNotNone(BenchmarkHarness())
        self.assertEqual(NodeStatus.OPEN.value, "open")


if __name__ == "__main__":
    unittest.main()
