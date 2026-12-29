"""Dual-regime budget-matched benchmark harness."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

from smartllm.adapters.base import DomainAdapter
from smartllm.config import SmartLLMConfig
from smartllm.core.orchestrator import Orchestrator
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


def _configure_for_baseline(
    base: SmartLLMConfig,
    baseline: BaselineKind,
    mode: EconomicMode,
) -> SmartLLMConfig:
    """Return a SmartLLMConfig tuned to reproduce the requested baseline under `mode`."""
    session_updates: dict[str, object] = {"mode": mode}
    if mode == EconomicMode.OVERNIGHT_LOCAL:
        session_updates["max_usd_budget"] = 0.0

    models = base.models
    concurrency = base.concurrency

    if baseline == BaselineKind.SINGLE_WORKER:
        session_updates["max_iterations"] = 1
        concurrency = concurrency.model_copy(
            update={
                "default_branch_width": 1,
                "easy_branch_width": 1,
                "hard_branch_width": 1,
            }
        )
    elif baseline == BaselineKind.SINGLE_CRITIC:
        session_updates["max_iterations"] = 1
        models = models.model_copy(update={"worker_model": models.critic_model})
        concurrency = concurrency.model_copy(
            update={
                "default_branch_width": 1,
                "easy_branch_width": 1,
                "hard_branch_width": 1,
            }
        )
    elif baseline == BaselineKind.BEST_OF_N_WORKER:
        session_updates["max_iterations"] = 1
        width = max(4, concurrency.default_branch_width)
        concurrency = concurrency.model_copy(
            update={
                "default_branch_width": width,
                "easy_branch_width": width,
                "hard_branch_width": width,
            }
        )
    elif baseline == BaselineKind.SEQUENTIAL_CRITIC:
        models = models.model_copy(update={"worker_model": models.critic_model})
        concurrency = concurrency.model_copy(
            update={
                "default_branch_width": 1,
                "easy_branch_width": 1,
                "hard_branch_width": 1,
            }
        )
    elif baseline == BaselineKind.SMARTLLM_HYBRID:
        pass

    return base.model_copy(
        update={
            "session": base.session.model_copy(update=session_updates),
            "models": models,
            "concurrency": concurrency,
        }
    )


class BenchmarkHarness:
    """Runs fixed task suites under dollar-matched and wall-clock-matched budgets."""

    def __init__(
        self,
        *,
        config: SmartLLMConfig | None = None,
        store: SearchStore | None = None,
        failure_ledger: FailureLedger | None = None,
        adapter: DomainAdapter | None = None,
        router: EffortRouter | None = None,
        embeddings: EmbeddingClient | None = None,
        task_runner: Callable[[TaskSpec, BaselineKind], RunResult | Awaitable[RunResult]]
        | None = None,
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
        effective_mode = mode or (
            self._config.session.mode if self._config is not None else EconomicMode.METERED_API
        )
        results: list[RunResult] = []

        if self._task_runner is not None:
            for task in tasks:
                outcome = self._task_runner(task, baseline)
                if inspect.isawaitable(outcome):
                    result = await outcome
                else:
                    result = outcome
                results.append(result)
            return BenchmarkSummary.from_results(
                baseline,
                results,
                mode=effective_mode,
            )

        if (
            self._config is None
            or self._store is None
            or self._failure_ledger is None
            or self._adapter is None
            or self._router is None
            or self._embeddings is None
        ):
            raise ValueError(
                "BenchmarkHarness requires either task_runner or all orchestrator dependencies "
                "(config, store, failure_ledger, adapter, router, embeddings)."
            )

        baseline_cfg = _configure_for_baseline(self._config, baseline, effective_mode)
        router = (
            EffortRouter(baseline_cfg, self._router._clients)
            if hasattr(self._router, "_clients")
            else self._router
        )
        orchestrator = Orchestrator(
            config=baseline_cfg,
            store=self._store,
            failure_ledger=self._failure_ledger,
            adapter=self._adapter,
            router=router,
            embeddings=self._embeddings,
        )
        for task in tasks:
            results.append(await orchestrator.run(task))

        return BenchmarkSummary.from_results(
            baseline,
            results,
            mode=effective_mode,
        )
