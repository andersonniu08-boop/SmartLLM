"""Anytime resumable AB-MCTS control loop orchestrator (Slice 5 stub)."""

from __future__ import annotations

from uuid import UUID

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


class RubricRequiredError(ValueError):
    """Raised when an open-ended domain lacks confirmed rubric_criteria before search."""


class Orchestrator:
    """Coordinates resumable search tree expansion, tiered verification, memory, and guardrails."""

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
            stagnation_prune_threshold=config.session.stagnation_window_k
        )
        self._probe_verifier = probe_verifier or ProbeVerifier(router, adapter)
        self._arbiter = arbiter or GenRMArbiter(router)
        self._event_sink = event_sink

    async def run(self, task: TaskSpec) -> RunResult:
        """Start a new resumable search session for `task` (Slice 5 stub)."""
        raise NotImplementedError("Slice 5: implement resumable AB-MCTS orchestrator.")

    async def resume(
        self,
        session_id: UUID,
        *,
        add_usd: float = 0.0,
        add_minutes: float = 0.0,
        add_tokens: int = 0,
        add_iterations: int = 0,
        widen: bool = False,
        escalate: bool = False,
    ) -> RunResult:
        """Resume an existing paused session with optional budget extension/steering."""
        raise NotImplementedError("Slice 5: implement session resume with budget/steering.")
