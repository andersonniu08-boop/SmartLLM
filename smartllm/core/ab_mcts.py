"""Adaptive Branching MCTS (AB-MCTS) selector with separated GEN vs. CONT posteriors."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from smartllm.types import NodePosterior, NodeStatus, SearchNode


class TreeAction(StrEnum):
    """Adaptive branching decision at a frontier node."""

    GEN = "gen"    # Spawn fresh parallel sibling branches from target_node
    CONT = "cont"  # Sequentially refine target_node


@dataclass(frozen=True, slots=True)
class SelectionDecision:
    """Result of traversing the search tree via Thompson Sampling."""

    action: TreeAction
    target_node_id: UUID
    sampled_score: float
    path: tuple[UUID, ...]


class ABMCTSSelector:
    """Thompson-sampling AB-MCTS selector over separated GEN/CONT Beta posteriors.

    Each node maintains:
      - `(gen_alpha, gen_beta)`: posterior over spawning new siblings from that node.
      - `(cont_alpha, cont_beta)`: posterior over refining that concrete node deeper.
    """

    def __init__(
        self,
        *,
        stagnation_prune_threshold: int = 3,
        rng: random.Random | None = None,
    ) -> None:
        self._stagnation_prune_threshold = stagnation_prune_threshold
        self._rng = rng or random.Random()

    def should_prune(self, node: SearchNode) -> bool:
        """Return True when a node has exhausted consecutive refinements without gain."""
        return (
            node.status is NodeStatus.OPEN
            and node.stagnation_count >= self._stagnation_prune_threshold
        )

    def select(
        self,
        root_id: UUID,
        nodes: dict[UUID, SearchNode],
        posteriors: dict[UUID, NodePosterior],
        children_by_parent: dict[UUID, list[UUID]],
    ) -> SelectionDecision:
        """Traverse from root choosing between virtual GEN and active child CONT."""
        current_id = root_id
        path: list[UUID] = [current_id]

        while True:
            current_post = posteriors.get(current_id) or NodePosterior(node_id=current_id)
            active_children = [
                cid
                for cid in children_by_parent.get(current_id, [])
                if nodes[cid].status is NodeStatus.OPEN
            ]

            gen_draw = self._rng.betavariate(current_post.gen_alpha, current_post.gen_beta)
            if not active_children:
                return SelectionDecision(
                    action=TreeAction.GEN,
                    target_node_id=current_id,
                    sampled_score=gen_draw,
                    path=tuple(path),
                )

            best_child_id: UUID | None = None
            best_child_draw = -1.0
            for cid in active_children:
                cpost = posteriors.get(cid) or NodePosterior(node_id=cid)
                draw = self._rng.betavariate(cpost.cont_alpha, cpost.cont_beta)
                if draw > best_child_draw:
                    best_child_draw = draw
                    best_child_id = cid

            if gen_draw >= best_child_draw or best_child_id is None:
                return SelectionDecision(
                    action=TreeAction.GEN,
                    target_node_id=current_id,
                    sampled_score=gen_draw,
                    path=tuple(path),
                )

            path.append(best_child_id)
            # If the chosen child has no active children yet, refine it directly (CONT);
            # otherwise descend and let the child decide between GEN vs its own children.
            grand_children = [
                gid
                for gid in children_by_parent.get(best_child_id, [])
                if nodes[gid].status is NodeStatus.OPEN
            ]
            if not grand_children:
                return SelectionDecision(
                    action=TreeAction.CONT,
                    target_node_id=best_child_id,
                    sampled_score=best_child_draw,
                    path=tuple(path),
                )
            current_id = best_child_id
