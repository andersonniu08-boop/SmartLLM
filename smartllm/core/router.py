"""Model-agnostic role router and dual-mode concurrency scheduler."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from uuid import UUID

from smartllm.config import SmartLLMConfig
from smartllm.core.budget import BudgetController
from smartllm.providers.base import (
    ModelClient,
    ModelRequest,
    ModelResponse,
    ProviderError,
    RateLimitError,
)
from smartllm.types import (
    ROLE_TO_SLOT,
    EconomicMode,
    FailureLesson,
    Role,
    RoleSlot,
    SessionHint,
    TaskSpec,
)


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
    lines: list[str] = [
        f"Task ID: {task.task_id}",
        f"Domain: {task.domain}",
        "Task Prompt:",
        task.prompt,
    ]

    sorted_paths = sorted(task.protected_paths)
    if sorted_paths:
        lines.append("")
        lines.append("Protected Paths (Read-Only):")
        for path in sorted_paths:
            lines.append(f"- {path}")

    sorted_rubric = sorted(
        task.rubric_criteria,
        key=lambda c: (c.criterion_id, c.description, c.required, c.verification_source),
    )
    if sorted_rubric:
        lines.append("")
        lines.append("Rubric Criteria:")
        for crit in sorted_rubric:
            req_label = "required" if crit.required else "optional"
            src = f" [source: {crit.verification_source}]" if crit.verification_source else ""
            lines.append(f"- ({crit.criterion_id}, {req_label}) {crit.description}{src}")

    sorted_hints = sorted(hints, key=lambda h: (h.created_at, str(h.hint_id)))
    if sorted_hints:
        lines.append("")
        lines.append("Steering Hints:")
        for hint in sorted_hints:
            scope = f" [node {hint.node_id}]" if hint.node_id is not None else ""
            lines.append(
                f"- ({hint.created_at.isoformat()}, {hint.hint_id}){scope} {hint.guidance}"
            )

    return "\n".join(lines)


def _select_lesson_subset(
    lessons: Sequence[FailureLesson],
    branch_index: int,
) -> tuple[FailureLesson, ...]:
    count = len(lessons)
    if count == 0:
        return ()
    if count == 1:
        return (lessons[0],)
    subset_size = max(1, (count + 1) // 2)
    if subset_size >= count:
        subset_size = count - 1
    offset = branch_index % count
    return tuple(lessons[(offset + j) % count] for j in range(subset_size))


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
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def effective_concurrency(self) -> int:
        return self._config.effective_max_concurrency()

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore_loop = loop
            self._semaphore = asyncio.Semaphore(self.effective_concurrency())
        return self._semaphore

    def _client_for_slot(self, slot: RoleSlot) -> ModelClient:
        if isinstance(self._clients, dict):
            if slot not in self._clients:
                raise ProviderError(f"No ModelClient configured for slot {slot.value!r}.")
            return self._clients[slot]
        return self._clients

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
        slot = ROLE_TO_SLOT[role]
        role_cfg = self._config.models.for_slot(slot)

        if role is Role.ESCALATION_WORKER:
            if not allow_escalation:
                raise EscalationBlockedError(
                    "Escalation worker requires allow_escalation=True."
                )
            if (
                self._budget_controller is not None
                and self._config.session.mode == EconomicMode.METERED_API
                and not self._budget_controller.has_escalation_headroom()
            ):
                raise EscalationBlockedError(
                    "Escalation blocked: insufficient budget headroom."
                )

        temperature = role_cfg.temperature
        if (
            not role_cfg.supports_temperature_with_thinking
            and role_cfg.reasoning_effort is not None
        ):
            temperature = None

        effective_seed = seed if seed is not None else role_cfg.seed

        return ModelRequest(
            role_slot=slot,
            role=role,
            model=role_cfg.model,
            prompt=prompt,
            shared_prefix=shared_prefix,
            effort=role_cfg.reasoning_effort,
            system_instruction=system_instruction,
            max_output_tokens=role_cfg.max_output_tokens,
            temperature=temperature,
            seed=effective_seed,
            node_id=node_id,
        )

    async def _execute_request(self, request: ModelRequest) -> ModelResponse:
        semaphore = self._get_semaphore()
        client = self._client_for_slot(request.role_slot)
        max_retries = self._config.concurrency.max_retries
        base_backoff = self._config.concurrency.base_backoff_seconds
        max_backoff = self._config.concurrency.max_backoff_seconds

        async with semaphore:
            attempt = 0
            while True:
                try:
                    response = await client.generate(request)
                    break
                except RateLimitError as err:
                    if attempt >= max_retries:
                        raise
                    delay = (
                        err.retry_after_seconds
                        if err.retry_after_seconds is not None
                        else min(base_backoff * (2**attempt), max_backoff)
                    )
                    attempt += 1
                    await self._sleep_fn(delay)

        if self._budget_controller is not None:
            self._budget_controller.record_usage(response.usage)
        return response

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
        request = self.build_request(
            role,
            prompt,
            shared_prefix=shared_prefix,
            system_instruction=system_instruction,
            seed=seed,
            node_id=node_id,
            allow_escalation=allow_escalation,
        )
        return await self._execute_request(request)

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
        if branch_width <= 0:
            raise ValueError(f"branch_width must be > 0, got {branch_width}.")

        shared_prefix = build_stable_prompt_prefix(task, hints)
        requests: list[ModelRequest] = []
        for idx in range(branch_width):
            template = DEFAULT_STRATEGY_TEMPLATES[idx % len(DEFAULT_STRATEGY_TEMPLATES)]
            lesson_subset = _select_lesson_subset(failure_lessons, idx)

            prompt_parts = [
                f"Branch #{idx + 1} | Strategy: {template.tag}",
                f"Directive: {template.directive}",
                "",
                "Current State Context:",
                node_context,
            ]
            if lesson_subset:
                prompt_parts.append("")
                prompt_parts.append("Known Failure Lessons to Avoid:")
                for lesson in lesson_subset:
                    prompt_parts.append(
                        f"- [{lesson.error_signature}] {lesson.hypothesis} -> "
                        f"{lesson.root_cause_lesson}"
                    )

            req = self.build_request(
                Role.EXPANDER,
                "\n".join(prompt_parts),
                shared_prefix=shared_prefix,
                node_id=node_id,
            )
            requests.append(
                replace(
                    req,
                    metadata={
                        "strategy_tag": template.tag,
                        "branch_index": idx,
                    },
                )
            )
        return requests

    async def fan_out(self, requests: Sequence[ModelRequest]) -> list[ModelResponse]:
        if not requests:
            return []
        return list(await asyncio.gather(*(self._execute_request(req) for req in requests)))
