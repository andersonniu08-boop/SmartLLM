"""Tier 0 deterministic candidate filtering and graded partial-progress ranking."""

from __future__ import annotations

from smartllm.types import GroundingSignal, SearchNode


class Tier0Ranker:
    """Ranks candidate nodes using graded Tier 0 deterministic signals (0 LLM tokens)."""

    @staticmethod
    def partition_passing(
        candidates: list[tuple[SearchNode, GroundingSignal]],
    ) -> tuple[list[tuple[SearchNode, GroundingSignal]], list[tuple[SearchNode, GroundingSignal]]]:
        """Split candidates into (clean Tier 0 passers, partial/failing candidates)."""
        passing: list[tuple[SearchNode, GroundingSignal]] = []
        failing: list[tuple[SearchNode, GroundingSignal]] = []
        for node, signal in candidates:
            if signal.passed_all and not signal.protected_path_violation:
                passing.append((node, signal))
            else:
                failing.append((node, signal))
        passing.sort(key=lambda item: item[1].rank_key(), reverse=True)
        failing.sort(key=lambda item: item[1].rank_key(), reverse=True)
        return passing, failing

    @staticmethod
    def top_k_for_critic(
        failing: list[tuple[SearchNode, GroundingSignal]],
        *,
        k: int = 3,
    ) -> list[tuple[SearchNode, GroundingSignal]]:
        """Select top-k non-violating partial failures to forward to the High Critic."""
        if k <= 0:
            return []
        eligible = [item for item in failing if not item[1].protected_path_violation]
        eligible.sort(key=lambda item: item[1].rank_key(), reverse=True)
        return eligible[:k]

    @staticmethod
    def deduplicate_by_error_signature(
        failing: list[tuple[SearchNode, GroundingSignal]],
    ) -> list[tuple[SearchNode, GroundingSignal]]:
        """Keep the highest-ranked candidate per distinct non-empty error_signature."""
        ordered = sorted(failing, key=lambda item: item[1].rank_key(), reverse=True)
        seen_signatures: set[str] = set()
        deduped: list[tuple[SearchNode, GroundingSignal]] = []
        for node, signal in ordered:
            sig = signal.error_signature
            if not sig:
                deduped.append((node, signal))
                continue
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                deduped.append((node, signal))
        return deduped
