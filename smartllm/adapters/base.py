"""Domain-agnostic adapter contract for SmartLLM."""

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


class DomainAdapter(Protocol):
    """Minimal contract every execution domain must implement."""

    @property
    def domain_name(self) -> str: ...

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
