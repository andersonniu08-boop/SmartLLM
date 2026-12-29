"""Tier 2 Generative Reward Model (GenRM) grouped tournament arbiter (Slice 4 stub)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from smartllm.core.router import EffortRouter
from smartllm.types import FailureLesson, GroundingSignal, ProbeEvidence, SearchNode


@dataclass(frozen=True, slots=True)
class ArbiterDecision:
    """Result of a Tier 2 GenRM audit or tournament selection."""

    selected_node_id: UUID | None
    accepted: bool
    rationale: str
    reward_scores: dict[UUID, float]
    extracted_lessons: tuple[FailureLesson, ...] = ()


class GenRMArbiter:
    """High-effort generative critic and grouped tournament selector (Slice 4 stub)."""

    def __init__(self, router: EffortRouter, *, group_size: int = 4) -> None:
        self._router = router
        self._group_size = group_size

    async def audit_passing_candidates(
        self,
        task_prompt: str,
        candidates: list[tuple[SearchNode, GroundingSignal, str]],
        probe_evidence: list[ProbeEvidence] | None = None,
    ) -> ArbiterDecision:
        """Audit Tier 0 passers (checking for reward-hacking/shortcuts) and pick winner."""
        raise NotImplementedError(
            "Slice 4: run High-effort GenRM CoT audit + tournament over passing candidates."
        )

    async def score_partial_failures(
        self,
        task_prompt: str,
        candidates: list[tuple[SearchNode, GroundingSignal, str]],
    ) -> ArbiterDecision:
        """Rank top-k partial failures via CoT critique and distill normalized failure lessons."""
        raise NotImplementedError(
            "Slice 4: run High-effort grouped critique and emit normalized FailureLessons."
        )
