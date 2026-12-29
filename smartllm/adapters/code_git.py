"""Stage 1 `code_git` DomainAdapter using isolated `git worktree` sandboxes (Slice 3 stub)."""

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

    def __init__(
        self,
        *,
        worktree_root: str | Path | None = None,
        command_timeout_seconds: float = 120.0,
    ) -> None:
        self._worktree_root = Path(worktree_root) if worktree_root else None
        self._command_timeout_seconds = command_timeout_seconds

    @property
    def domain_name(self) -> str:
        return "code_git"

    @property
    def has_deterministic_tier0(self) -> bool:
        return True

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
        raise NotImplementedError(
            "Slice 3: create detached ref refs/smartllm/<session_id>/root and hash protected_paths."
        )

    async def isolate_env(self, state: StateRef) -> EnvHandle:
        raise NotImplementedError(
            "Slice 3: create isolated detached git worktree under managed temp directory."
        )

    async def release_env(self, env: EnvHandle) -> None:
        raise NotImplementedError(
            "Slice 3: tear down git worktree idempotently and prune stale worktree metadata."
        )

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
        raise NotImplementedError(
            "Slice 3: parse unified diff / edit blocks, enforce protected_paths, "
            "compute diff_stat, and commit refs/smartllm/<session_id>/<node_id>."
        )

    async def verify_deterministic(
        self, env: EnvHandle, state: StateRef
    ) -> GroundingSignal:
        raise NotImplementedError(
            "Slice 3: verify protected_paths SHA integrity, run Tier 0 commands with timeout, "
            "and return graded GroundingSignal + normalized error_signature."
        )

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult:
        raise NotImplementedError(
            "Slice 3: execute probe in separate isolated worktree without mutating candidate ref."
        )

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str:
        raise NotImplementedError(
            "Slice 3: render bounded git diff and graded GroundingSignal for Tier 2 Critic."
        )
