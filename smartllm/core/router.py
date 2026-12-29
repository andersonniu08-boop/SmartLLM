"""Role-based effort router and orthogonal expansion strategy templates."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from smartllm.config import RoleModelPolicy, default_role_policies
from smartllm.providers.base import ModelClient, ModelRequest, ModelResponse
from smartllm.types import Role


@dataclass(frozen=True, slots=True)
class StrategyTemplate:
    """Orthogonal expansion strategy to prevent diversity collapse during GEN fan-out."""

    tag: str
    directive: str


DEFAULT_STRATEGY_TEMPLATES: tuple[StrategyTemplate, ...] = (
    StrategyTemplate(
        tag="minimal_fix",
        directive="Make the smallest, most localized edit that directly resolves the root cause.",
    ),
    StrategyTemplate(
        tag="structural_refactor",
        directive="Fix the underlying structural/invariant flaw cleanly rather than patching symptoms.",
    ),
    StrategyTemplate(
        tag="alternative_algorithm",
        directive="Propose a fundamentally different algorithm or control-flow approach.",
    ),
    StrategyTemplate(
        tag="defensive_guard",
        directive="Harden boundary conditions, input validation, and edge-case handling.",
    ),
)


class EffortRouter:
    """Dispatches role-scoped ModelRequests with configured effort tiers."""

    def __init__(
        self,
        client: ModelClient,
        policies: dict[Role, RoleModelPolicy] | None = None,
    ) -> None:
        self._client = client
        self._policies = policies or default_role_policies()

    def policy_for(self, role: Role) -> RoleModelPolicy:
        return self._policies[role]

    def build_request(
        self,
        role: Role,
        prompt: str,
        *,
        system_instruction: str | None = None,
        seed: int | None = None,
        node_id: UUID | None = None,
    ) -> ModelRequest:
        policy = self.policy_for(role)
        return ModelRequest(
            role=role,
            model=policy.model,
            effort=policy.effort,
            prompt=prompt,
            system_instruction=system_instruction,
            max_output_tokens=policy.max_output_tokens,
            temperature=policy.temperature,
            seed=seed,
            node_id=node_id,
        )

    async def invoke(
        self,
        role: Role,
        prompt: str,
        *,
        system_instruction: str | None = None,
        seed: int | None = None,
        node_id: UUID | None = None,
    ) -> ModelResponse:
        request = self.build_request(
            role=role,
            prompt=prompt,
            system_instruction=system_instruction,
            seed=seed,
            node_id=node_id,
        )
        return await self._client.generate(request)
