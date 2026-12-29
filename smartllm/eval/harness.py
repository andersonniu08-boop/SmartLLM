"""Dual-regime budget-matched benchmark harness (Slice 5 stub)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from smartllm.adapters.base import DomainAdapter
from smartllm.config import SmartLLMConfig
from smartllm.core.router import EffortRouter
from smartllm.memory.store import FailureLedger, SearchStore
from smartllm.providers.base import EmbeddingClient
from smartllm.types import EconomicMode, RunResult, TaskSpec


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
    mode: EconomicMode
    total_tasks: int
    oracle_pass_at_tree: float
    selected_pass_at_1: float
    mean_total_tokens: float
    mean_thought_tokens: float
    mean_usd: float
    mean_active_compute_seconds: float
    circuit_breaker_trips: int = 0
    results: tuple[RunResult, ...] = ()

    @classmethod
    def from_results(
        cls,
        baseline: BaselineKind,
        results: list[RunResult],
        *,
        mode: EconomicMode = EconomicMode.METERED_API,
    ) -> BenchmarkSummary:
        if not results:
            return cls(
                baseline=baseline,
                mode=mode,
                total_tasks=0,
                oracle_pass_at_tree=0.0,
                selected_pass_at_1=0.0,
                mean_total_tokens=0.0,
                mean_thought_tokens=0.0,
                mean_usd=0.0,
                mean_active_compute_seconds=0.0,
                circuit_breaker_trips=0,
                results=(),
            )
        n = len(results)
        return cls(
            baseline=baseline,
            mode=mode,
            total_tasks=n,
            oracle_pass_at_tree=sum(1 for r in results if r.oracle_solved) / n,
            selected_pass_at_1=sum(1 for r in results if r.solved) / n,
            mean_total_tokens=sum(r.total_tokens for r in results) / n,
            mean_thought_tokens=sum(r.thought_tokens for r in results) / n,
            mean_usd=sum(r.total_usd for r in results) / n,
            mean_active_compute_seconds=sum(r.active_compute_seconds for r in results) / n,
            circuit_breaker_trips=sum(1 for r in results if r.stop_reason == "paused_stagnation"),
            results=tuple(results),
        )


class BenchmarkHarness:
    """Runs fixed task suites under dollar-matched and wall-clock-matched budgets (Slice 5 stub)."""

    def __init__(
        self,
        *,
        config: SmartLLMConfig | None = None,
        store: SearchStore | None = None,
        failure_ledger: FailureLedger | None = None,
        adapter: DomainAdapter | None = None,
        router: EffortRouter | None = None,
        embeddings: EmbeddingClient | None = None,
        task_runner: Callable[[TaskSpec, BaselineKind], RunResult] | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._failure_ledger = failure_ledger
        self._adapter = adapter
        self._router = router
        self._embeddings = embeddings
        self._task_runner = task_runner

    async def evaluate_suite(
        self,
        tasks: list[TaskSpec],
        baseline: BaselineKind,
        *,
        mode: EconomicMode | None = None,
    ) -> BenchmarkSummary:
        raise NotImplementedError(
            "Slice 5: execute matched-budget baseline runs and compute diagnostic metrics."
        )
