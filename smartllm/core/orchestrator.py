"""Anytime AB-MCTS control loop orchestrator (Slice 5 stub)."""

from __future__ import annotations

from smartllm.adapters.base import DomainAdapter
from smartllm.config import SmartLLMConfig
from smartllm.core.ab_mcts import ABMCTSSelector
from smartllm.core.router import EffortRouter
from smartllm.interface.events import EventSink
from smartllm.memory.store import FailureLedger, SearchStore
from smartllm.providers.base import EmbeddingClient
from smartllm.types import RunResult, TaskSpec
from smartllm.verifiers.tier1_probe import ProbeVerifier
from smartllm.verifiers.tier2_genrm import GenRMArbiter


class Orchestrator:
    """Coordinates search tree expansion, tiered verification, memory, and guardrails."""

    def __init__(
        self,
        *,
        config: SmartLLMConfig,
        store: SearchStore,
        failure_ledger: FailureLedger,
        adapter: DomainAdapter,
        router: EffortRouter,
        embeddings: EmbeddingClient,
        selector: ABMCTSSelector | None = None,
        probe_verifier: ProbeVerifier | None = None,
        arbiter: GenRMArbiter | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._failure_ledger = failure_ledger
        self._adapter = adapter
        self._router = router
        self._embeddings = embeddings
        self._selector = selector or ABMCTSSelector(
            stagnation_prune_threshold=config.budget.stagnation_prune_threshold
        )
        self._probe_verifier = probe_verifier
        self._arbiter = arbiter
        self._event_sink = event_sink

    async def run(self, task: TaskSpec) -> RunResult:
        """Execute the interruptible anytime AB-MCTS loop for `task` (Slice 5 stub)."""
        raise NotImplementedError(
            "Slice 5: implement Planner triage, AB-MCTS select/expand/verify/backprop loop, "
            "failure-ledger upsert, and stagnation/escalation guardrails."
        )
