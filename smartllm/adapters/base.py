"""Domain-agnostic adapter contract for SmartLLM.

Frozen public interface for Stage 1 — Part 1 (Slice 3).
"""

from __future__ import annotations

from typing import Protocol

from smartllm.types import (
    EnvHandle,
    GroundingSignal,
    ModelOutput,
    ProbeInput,
    ProbeResult,
    StateRef,
    TaskSpec,
)


class ProtectedPathViolationError(PermissionError):
    """Raised or recorded when a candidate attempts to modify read-only protected_paths."""

    def __init__(self, violated_paths: tuple[str, ...]) -> None:
        self.violated_paths = violated_paths
        super().__init__(
            f"Candidate patch violated protected_paths: {', '.join(violated_paths)}"
        )


class DomainAdapter(Protocol):
    """Minimal contract every execution domain must implement."""

    @property
    def domain_name(self) -> str: ...

    @property
    def has_deterministic_tier0(self) -> bool: ...

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef: ...

    async def isolate_env(self, state: StateRef) -> EnvHandle: ...

    async def release_env(self, env: EnvHandle) -> None: ...

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef: ...

    async def verify_deterministic(
        self, env: EnvHandle, state: StateRef
    ) -> GroundingSignal: ...

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult: ...

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str: ...
