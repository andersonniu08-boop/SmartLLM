"""Stage 1 `code_git` DomainAdapter stub using isolated `git worktree` sandboxes.

Implementation notes for Slice 3:
- Never mutate the user's active branch; commit candidate snapshots on detached
  internal refs under `refs/smartllm/<run_id>/<node_id>`.
- Enforce `TaskSpec.protected_paths` before running Tier 0 commands so candidates
  cannot reward-hack by editing evaluation tests.
- Parse build / typecheck / pytest outputs into a graded `GroundingSignal`
  (`stage_reached`, `passed_checks/total_checks`, normalized `error_signature` hash,
  and `diff_lines`).
"""

from __future__ import annotations

from pathlib import Path

from smartllm.types import (
    EnvHandle,
    GroundingSignal,
    ModelOutput,
    ProbeInput,
    ProbeResult,
    StateRef,
    TaskSpec,
)


class CodeGitAdapter:
    """Git worktree implementation of DomainAdapter (Slice 3 stub)."""

    def __init__(self, worktree_root: str | Path | None = None) -> None:
        self._worktree_root = Path(worktree_root) if worktree_root else None

    @property
    def domain_name(self) -> str:
        return "code_git"

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
        raise NotImplementedError(
            "Slice 3: resolve task.base_ref to an immutable git commit SHA."
        )

    async def isolate_env(self, state: StateRef) -> EnvHandle:
        raise NotImplementedError(
            "Slice 3: create detached git worktree under worktree_root."
        )

    async def release_env(self, env: EnvHandle) -> None:
        raise NotImplementedError(
            "Slice 3: remove git worktree cleanly and prune stale metadata."
        )

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
        raise NotImplementedError(
            "Slice 3: validate protected_paths, apply patch, and commit detached snapshot."
        )

    async def verify_deterministic(
        self, env: EnvHandle, state: StateRef
    ) -> GroundingSignal:
        raise NotImplementedError(
            "Slice 3: execute Tier 0 commands and return graded GroundingSignal."
        )

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult:
        raise NotImplementedError(
            "Slice 3: execute distinguishing probe inside isolated worktree."
        )

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str:
        raise NotImplementedError(
            "Slice 3: render bounded git diff + graded grounding summary for Tier 2 Critic."
        )
