"""Adaptive Branching MCTS (AB-MCTS) selector with separated GEN vs. CONT posteriors."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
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
    """Thompson-sampling AB-MCTS selector over separated GEN/CONT Beta posteriors."""

    def __init__(
        self,
        *,
        stagnation_prune_threshold: int = 3,
        rng: random.Random | None = None,
    ) -> None:
        if stagnation_prune_threshold < 1:
            raise ValueError("stagnation_prune_threshold must be >= 1")
        self._stagnation_prune_threshold = stagnation_prune_threshold
        self._rng = rng or random.Random()

    def should_prune(self, node: SearchNode) -> bool:
        """Return True when an open node has exhausted consecutive refinements without gain."""
        return (
            node.status is NodeStatus.OPEN
            and node.stagnation_count >= self._stagnation_prune_threshold
        )

    def prune_candidates(self, nodes: Sequence[SearchNode]) -> list[UUID]:
        """Return node_ids of all open nodes meeting the stagnation pruning threshold."""
        return [n.node_id for n in nodes if self.should_prune(n)]

    def select(
        self,
        root_id: UUID,
        nodes: dict[UUID, SearchNode],
        posteriors: dict[UUID, NodePosterior],
        children_by_parent: dict[UUID, list[UUID]],
    ) -> SelectionDecision:
        """Traverse from root choosing between virtual GEN and active child CONT."""
        if root_id not in nodes:
            raise KeyError(root_id)
        current_id = root_id
        path: list[UUID] = [current_id]

        while True:
            current_post = posteriors.get(current_id) or NodePosterior(node_id=current_id)
            active_children = [
                cid
                for cid in children_by_parent.get(current_id, [])
                if cid in nodes and nodes[cid].status is NodeStatus.OPEN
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
            grand_children = [
                gid
                for gid in children_by_parent.get(best_child_id, [])
                if gid in nodes and nodes[gid].status is NodeStatus.OPEN
            ]
            if not grand_children:
                return SelectionDecision(
                    action=TreeAction.CONT,
                    target_node_id=best_child_id,
                    sampled_score=best_child_draw,
                    path=tuple(path),
                )
            current_id = best_child_id

    def backpropagate_path(
        self,
        path: Sequence[UUID],
        action: TreeAction,
        reward: float,
        posteriors: dict[UUID, NodePosterior],
    ) -> list[tuple[UUID, str]]:
        """Update separated GEN/CONT posteriors along `path` and return (node_id, 'gen'|'cont')."""
        if not math.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward!r}")
        if action not in (TreeAction.GEN, TreeAction.CONT):
            raise ValueError(f"Unsupported tree action: {action!r}")
        if not path:
            return []

        clamped = min(max(reward, 0.0), 1.0)
        updates: list[tuple[UUID, str]] = []

        for ancestor_id in path[:-1]:
            post = posteriors.get(ancestor_id)
            if post is None:
                post = NodePosterior(node_id=ancestor_id)
                posteriors[ancestor_id] = post
            post.update_cont(clamped)
            updates.append((ancestor_id, "cont"))

        target_id = path[-1]
        target_post = posteriors.get(target_id)
        if target_post is None:
            target_post = NodePosterior(node_id=target_id)
            posteriors[target_id] = target_post

        if action == TreeAction.GEN:
            target_post.update_gen(clamped)
            updates.append((target_id, "gen"))
        else:
            target_post.update_cont(clamped)
            updates.append((target_id, "cont"))

        return updates
