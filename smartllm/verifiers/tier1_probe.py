"""Tier 1 active probing: synthesize distinguishing inputs as Arbiter evidence (Slice 4 stub)."""

from __future__ import annotations

from smartllm.adapters.base import DomainAdapter
from smartllm.core.router import EffortRouter
from smartllm.types import ProbeEvidence, ProbeInput, SearchNode, UsageRecord


class ProbeVerifier:
    """Synthesizes distinguishing probes and executes surviving candidates to gather evidence.

    By design, Tier 1 probes emit `ProbeEvidence` for the Tier 2 GenRM Arbiter rather than
    acting as hard automatic filters, avoiding false rejections from buggy generated probes.
    """

    def __init__(self, router: EffortRouter, adapter: DomainAdapter) -> None:
        self._router = router
        self._adapter = adapter
        self.last_usage: list[UsageRecord] = []

    async def synthesize_probes(
        self,
        task_prompt: str,
        candidates: list[SearchNode],
        *,
        max_probes: int = 3,
        shared_prefix: str = "",
    ) -> list[ProbeInput]:
        raise NotImplementedError(
            "Slice 4: prompt PROBE_SYNTHESIZER to generate distinguishing inputs."
        )

    async def gather_evidence(
        self,
        task_prompt: str,
        candidates: list[SearchNode],
        *,
        max_probes: int = 3,
        shared_prefix: str = "",
    ) -> list[ProbeEvidence]:
        raise NotImplementedError(
            "Slice 4: run probes across isolated candidate envs and collect ProbeEvidence."
        )
