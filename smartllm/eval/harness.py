"""Budget-matched benchmark harness logging Oracle Pass@Tree vs. Selected Pass@1 (Part 2 stub)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from smartllm.types import RunResult, TaskSpec


class BaselineKind(StrEnum):
    SINGLE_WORKER = "single_worker"
    SINGLE_CRITIC = "single_critic"
    BEST_OF_N_WORKER = "best_of_n_worker"
    SEQUENTIAL_CRITIC = "sequential_critic"
    SMARTLLM_HYBRID = "smartllm_hybrid"


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Diagnostic split separating exploration coverage from verification selection."""

    baseline: BaselineKind
    total_tasks: int
    oracle_pass_at_tree: float
    selected_pass_at_1: float
    mean_total_tokens: float
    mean_thought_tokens: float
    mean_usd: float
    mean_active_compute_seconds: float

    @classmethod
    def from_results(
        cls, baseline: BaselineKind, results: list[RunResult]
    ) -> BenchmarkSummary:
        if not results:
            return cls(
                baseline=baseline,
                total_tasks=0,
                oracle_pass_at_tree=0.0,
                selected_pass_at_1=0.0,
                mean_total_tokens=0.0,
                mean_thought_tokens=0.0,
                mean_usd=0.0,
                mean_active_compute_seconds=0.0,
            )
        n = len(results)
        return cls(
            baseline=baseline,
            total_tasks=n,
            oracle_pass_at_tree=sum(1 for r in results if r.oracle_solved) / n,
            selected_pass_at_1=sum(1 for r in results if r.solved) / n,
            mean_total_tokens=sum(r.total_tokens for r in results) / n,
            mean_thought_tokens=sum(r.thought_tokens for r in results) / n,
            mean_usd=sum(r.total_usd for r in results) / n,
            mean_active_compute_seconds=sum(r.active_compute_seconds for r in results) / n,
        )


class BenchmarkHarness:
    """Runs fixed task suites under dollar-matched and wall-clock-matched budgets (Slice 5 stub)."""

    async def evaluate_suite(
        self,
        tasks: list[TaskSpec],
        baseline: BaselineKind,
    ) -> BenchmarkSummary:
        raise NotImplementedError(
            "Part 2 / Slice 5: execute matched-budget baseline runs and compute scaling curves."
        )
