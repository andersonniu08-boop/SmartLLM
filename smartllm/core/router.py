"""Model-agnostic role router and dual-mode concurrency scheduler (Slice 2 stub)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

from smartllm.config import SmartLLMConfig
from smartllm.core.budget import BudgetController
from smartllm.providers.base import ModelClient, ModelRequest, ModelResponse
from smartllm.types import FailureLesson, Role, RoleSlot, SessionHint, TaskSpec


@dataclass(frozen=True, slots=True)
class StrategyTemplate:
    """Orthogonal expansion strategy preventing diversity collapse during GEN fan-out."""

    tag: str
    directive: str


DEFAULT_STRATEGY_TEMPLATES: tuple[StrategyTemplate, ...] = (
    StrategyTemplate(
        tag="minimal_fix",
        directive="Make the smallest, most localized edit that directly resolves the root cause.",
    ),
    StrategyTemplate(
        tag="structural_refactor",
        directive=(
            "Fix the underlying structural or invariant flaw cleanly "
            "rather than patching symptoms."
        ),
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


class EscalationBlockedError(RuntimeError):
    """Raised when escalation is attempted without explicit approval or budget headroom."""


def build_stable_prompt_prefix(
    task: TaskSpec,
    hints: Sequence[SessionHint] = (),
) -> str:
    """Construct a byte-stable shared prompt prefix for API prompt caching & local KV reuse."""
    raise NotImplementedError(
        "Slice 2: render deterministic shared prefix from task prompt, rubric, and sorted hints."
    )


class EffortRouter:
    """Routes role invocations across the 5 pluggable model slots with dual-mode scheduling."""

    def __init__(
        self,
        config: SmartLLMConfig,
        clients: dict[RoleSlot, ModelClient] | ModelClient,
        *,
        budget_controller: BudgetController | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._clients = clients
        self._budget_controller = budget_controller
        self._sleep_fn = sleep_fn

    def effective_concurrency(self) -> int:
        raise NotImplementedError("Slice 2: return mode-aware concurrency bound.")

    def build_request(
        self,
        role: Role,
        prompt: str,
        *,
        shared_prefix: str = "",
        system_instruction: str | None = None,
        seed: int | None = None,
        node_id: UUID | None = None,
        allow_escalation: bool = False,
    ) -> ModelRequest:
        raise NotImplementedError(
            "Slice 2: resolve Role -> RoleSlot config, enforce escalation guard, "
            "and omit unsupported temperature."
        )

    async def invoke(
        self,
        role: Role,
        prompt: str,
        *,
        shared_prefix: str = "",
        system_instruction: str | None = None,
        seed: int | None = None,
        node_id: UUID | None = None,
        allow_escalation: bool = False,
    ) -> ModelResponse:
        raise NotImplementedError(
            "Slice 2: dispatch request through semaphore with RateLimitError exponential backoff."
        )

    def build_gen_requests(
        self,
        task: TaskSpec,
        node_context: str,
        *,
        branch_width: int,
        failure_lessons: Sequence[FailureLesson] = (),
        hints: Sequence[SessionHint] = (),
        node_id: UUID | None = None,
    ) -> list[ModelRequest]:
        raise NotImplementedError(
            "Slice 2: build N orthogonal worker requests with stable prefix + varied lessons."
        )

    async def fan_out(self, requests: Sequence[ModelRequest]) -> list[ModelResponse]:
        raise NotImplementedError(
            "Slice 2: execute requests respecting metered_api vs overnight_local concurrency."
        )
