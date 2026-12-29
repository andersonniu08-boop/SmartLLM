"""Budget-matched benchmark harness logging Oracle Pass@Tree vs. Selected Pass@1 (Slice 5 stub)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from smartllm.types import RunResult, TaskSpec


class BaselineKind(StrEnum):
    SINGLE_LOW = "single_low"
    SINGLE_HIGH = "single_high"
    BEST_OF_N_LOW = "best_of_n_low"
    SEQUENTIAL_HIGH = "sequential_high"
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
    mean_wall_clock_seconds: float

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
                mean_wall_clock_seconds=0.0,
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
            mean_wall_clock_seconds=sum(r.wall_clock_seconds for r in results) / n,
        )


class BenchmarkHarness:
    """Runs fixed task suites under strictly matched USD/token budgets (Slice 5 stub)."""

    async def evaluate_suite(
        self,
        tasks: list[TaskSpec],
        baseline: BaselineKind,
    ) -> BenchmarkSummary:
        raise NotImplementedError(
            "Slice 5: execute matched-budget baseline runs and compute scaling curves."
        )
