"""Anytime resumable AB-MCTS control loop orchestrator."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import replace
from uuid import UUID

from smartllm.adapters.base import DomainAdapter
from smartllm.config import SmartLLMConfig
from smartllm.core.ab_mcts import ABMCTSSelector, SelectionDecision, TreeAction
from smartllm.core.budget import (
    BudgetController,
    IterationSignal,
    StagnationCircuitBreaker,
)
from smartllm.core.router import (
    DEFAULT_STRATEGY_TEMPLATES,
    EffortRouter,
    EscalationBlockedError,
    build_stable_prompt_prefix,
)
from smartllm.interface.events import EventSink
from smartllm.memory.models import SessionCaps, SessionNotFoundError, StepCheckpoint
from smartllm.memory.store import FailureLedger, SearchStore
from smartllm.providers.base import EmbeddingClient, EmbeddingTask, ModelRequest, ModelResponse
from smartllm.types import (
    ActionOrigin,
    DifficultyTier,
    DiffStat,
    FailureLesson,
    GroundingSignal,
    ModelOutput,
    NodePosterior,
    NodeStatus,
    ProbeEvidence,
    Role,
    RunResult,
    SearchNode,
    SessionEvent,
    SessionHint,
    SessionRecord,
    SessionStatus,
    TaskSpec,
    UsageRecord,
    VerificationStage,
)
from smartllm.verifiers.tier0 import Tier0Ranker
from smartllm.verifiers.tier1_probe import ProbeVerifier, extract_json_value
from smartllm.verifiers.tier2_genrm import ArbiterDecision, GenRMArbiter

_PAUSE_OPTIONS: tuple[str, ...] = (
    "(a) Stop and return best candidate",
    "(b) Add budget and widen search",
    "(c) Escalate to escalate_model",
)


class RubricRequiredError(ValueError):
    """Raised when an open-ended domain lacks confirmed rubric_criteria before search."""


def _parse_difficulty_tier(text: str) -> DifficultyTier:
    """Parse Planner response into DifficultyTier, defaulting to MEDIUM on fallback."""
    parsed = extract_json_value(text, prefer_array=False)
    if isinstance(parsed, dict):
        raw_diff = str(parsed.get("difficulty") or parsed.get("tier") or "").strip().lower()
        for tier in DifficultyTier:
            if raw_diff == tier.value:
                return tier
    lowered = text.lower()
    if "hard" in lowered:
        return DifficultyTier.HARD
    if "easy" in lowered:
        return DifficultyTier.EASY
    return DifficultyTier.MEDIUM


def _branch_width_for_difficulty(config: SmartLLMConfig, tier: DifficultyTier) -> int:
    if tier == DifficultyTier.EASY:
        return config.concurrency.easy_branch_width
    if tier == DifficultyTier.HARD:
        return config.concurrency.hard_branch_width
    return config.concurrency.default_branch_width


def _parse_model_output(text: str, *, default_strategy: str) -> ModelOutput:
    """Convert raw model response text into a structured ModelOutput."""
    parsed = extract_json_value(text, prefer_array=False)
    if isinstance(parsed, dict):
        raw_patch = parsed.get("patch_text") or parsed.get("patch") or parsed.get("diff")
        if isinstance(raw_patch, str) and raw_patch.strip():
            hypothesis = str(parsed.get("hypothesis") or "").strip()
            strategy = str(parsed.get("strategy_tag") or default_strategy).strip()
            return ModelOutput(
                raw_text=text,
                hypothesis=hypothesis,
                patch_text=raw_patch,
                strategy_tag=strategy or default_strategy,
            )

    hypothesis = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("hypothesis:"):
            hypothesis = stripped.split(":", 1)[1].strip()
            break
        if not stripped.startswith(("<<<", "---", "+++", "diff ", "```")):
            hypothesis = stripped[:200]
            break

    return ModelOutput(
        raw_text=text,
        hypothesis=hypothesis,
        patch_text=text,
        strategy_tag=default_strategy,
    )


def _format_distilled_summary(output: ModelOutput, signal: GroundingSignal) -> str:
    """Build a bounded plain-text summary of a candidate's outcome for future prompts."""
    parts = [
        f"stage={signal.stage_reached.value}",
        f"score={signal.deterministic_score:.3f}",
        f"checks={signal.passed_checks}/{signal.total_checks}",
    ]
    if output.hypothesis:
        parts.append(f"hypothesis={output.hypothesis}")
    if signal.error_signature:
        parts.append(f"error_signature={signal.error_signature}")
    if signal.error_excerpt:
        excerpt = signal.error_excerpt.strip().splitlines()[-1][:240]
        parts.append(f"excerpt={excerpt}")
    return " | ".join(parts)


def _build_node_context(
    parent: SearchNode,
    hints: Sequence[SessionHint] = (),
) -> str:
    """Assemble bounded parent state context for GEN or CONT expansion."""
    lines = [
        f"Parent Node: {parent.node_id} (depth={parent.depth}, strategy={parent.strategy_tag})",
        f"State Ref: {parent.state_ref.ref_id}",
    ]
    if parent.hypothesis:
        lines.append(f"Hypothesis: {parent.hypothesis}")
    if parent.distilled_summary:
        lines.append(f"Distilled Summary: {parent.distilled_summary}")
    if parent.grounding is not None:
        g = parent.grounding
        lines.append(
            f"Last Tier 0: stage={g.stage_reached.value}, score={g.deterministic_score:.3f}, "
            f"checks={g.passed_checks}/{g.total_checks}"
        )
        if g.error_signature:
            lines.append(f"Error Signature: {g.error_signature}")
        if g.error_excerpt:
            lines.append("Error Excerpt:")
            lines.append(g.error_excerpt)

    node_hints = [h for h in hints if h.node_id == parent.node_id]
    if node_hints:
        lines.append("")
        lines.append("Node-Specific Steering Hints:")
        for hint in node_hints:
            lines.append(f"- {hint.guidance}")
    return "\n".join(lines)


def _best_node_from_map(nodes: dict[UUID, SearchNode]) -> SearchNode | None:
    """Return the highest-ranked non-violating evaluated node, or None."""
    best_node: SearchNode | None = None
    best_grounding: GroundingSignal | None = None
    for node in nodes.values():
        g = node.grounding
        if g is None or g.protected_path_violation:
            continue
        if best_grounding is None or g.rank_key() > best_grounding.rank_key():
            best_node = node
            best_grounding = g
    return best_node


def _make_lesson_signature(lesson: FailureLesson) -> str:
    if lesson.error_signature.strip():
        return lesson.error_signature.strip()
    digest = hashlib.sha256(lesson.root_cause_lesson.encode("utf-8")).hexdigest()[:12]
    return f"lesson-{digest}"


class Orchestrator:
    """Coordinates resumable search tree expansion, tiered verification, memory, and guardrails."""

    def __init__(
        self,
        *,
        config: SmartLLMConfig,
        store: SearchStore,
        failure_ledger: FailureLedger,
        adapter: DomainAdapter,
        router: EffortRouter,
        embeddings: EmbeddingClient,
        selector: ABMCTSSelector | None = None,
        probe_verifier: ProbeVerifier | None = None,
        arbiter: GenRMArbiter | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._failure_ledger = failure_ledger
        self._adapter = adapter
        self._router = router
        self._embeddings = embeddings
        self._selector = selector or ABMCTSSelector(
            stagnation_prune_threshold=config.session.stagnation_window_k
        )
        self._probe_verifier = probe_verifier or ProbeVerifier(router, adapter)
        self._arbiter = arbiter or GenRMArbiter(router)
        self._event_sink = event_sink

    async def _emit_to_sink(self, event: SessionEvent) -> None:
        if self._event_sink is not None:
            await self._event_sink.emit(event)

    async def _record_event(self, event: SessionEvent) -> SessionEvent:
        persisted = await self._store.append_event(event)
        await self._emit_to_sink(persisted)
        return persisted

    async def _embed_lessons(
        self,
        raw_lessons: Sequence[FailureLesson],
        *,
        session_id: UUID,
        domain: str,
        valid_node_ids: set[UUID],
    ) -> tuple[FailureLesson, ...]:
        if not raw_lessons:
            return ()

        deduped: dict[str, FailureLesson] = {}
        for lesson in raw_lessons:
            sig = _make_lesson_signature(lesson)
            filtered_nodes = tuple(
                dict.fromkeys(uid for uid in lesson.node_ids if uid in valid_node_ids)
            )
            if sig in deduped:
                existing = deduped[sig]
                merged_nodes = tuple(dict.fromkeys((*existing.node_ids, *filtered_nodes)))
                deduped[sig] = replace(
                    existing,
                    occurrence_count=existing.occurrence_count + lesson.occurrence_count,
                    node_ids=merged_nodes,
                )
            else:
                deduped[sig] = replace(
                    lesson,
                    session_id=session_id,
                    domain=domain,
                    error_signature=sig,
                    node_ids=filtered_nodes,
                )

        embedded: list[FailureLesson] = []
        for lesson in deduped.values():
            embed_text = " ".join(
                part
                for part in (
                    lesson.error_signature,
                    lesson.hypothesis,
                    lesson.root_cause_lesson,
                )
                if part
            )
            vector = await self._embeddings.embed(embed_text, EmbeddingTask.DOCUMENT)
            embedded.append(
                replace(
                    lesson,
                    embedding=vector,
                    embedding_model=self._embeddings.model_name,
                )
            )
        return tuple(embedded)

    async def run(self, task: TaskSpec) -> RunResult:
        """Start a new resumable search session for `task`."""
        if not self._adapter.has_deterministic_tier0 and not task.rubric_criteria:
            raise RubricRequiredError(
                f"Domain {self._adapter.domain_name!r} has no deterministic Tier 0 oracle; "
                "confirmed rubric_criteria are required before starting search."
            )

        caps = self._config.session.to_session_caps()
        session = await self._store.create_session(
            task,
            caps,
            mode=self._config.session.mode,
            rubric_criteria=task.rubric_criteria,
        )
        budget = BudgetController(caps, mode=session.mode)

        task_with_session_id = replace(
            task,
            metadata={**task.metadata, "session_id": str(session.session_id)},
        )
        root_state = await self._adapter.snapshot_initial_state(task_with_session_id)
        root_node = SearchNode(
            session_id=session.session_id,
            state_ref=root_state,
            depth=0,
            hypothesis="Initial state",
            strategy_tag="root",
            action_origin=ActionOrigin.ROOT,
            status=NodeStatus.OPEN,
        )
        root_node = await self._store.add_node(root_node)

        planner_prompt = (
            "Classify the difficulty of this task as 'easy', 'medium', or 'hard' "
            "to calibrate initial parallel branching width.\n"
            'Respond with JSON: {"difficulty": "easy" | "medium" | "hard", "rationale": "..."}\n\n'
            f"Task ({task.domain}):\n{task.prompt}"
        )
        planner_resp = await self._router.invoke(
            Role.PLANNER,
            planner_prompt,
            shared_prefix=build_stable_prompt_prefix(task),
            node_id=root_node.node_id,
        )
        budget.record_usage(planner_resp.usage)
        await self._store.record_usage(session.session_id, planner_resp.usage)

        difficulty = _parse_difficulty_tier(planner_resp.text)
        branch_width = _branch_width_for_difficulty(self._config, difficulty)

        await self._record_event(
            SessionEvent(
                session_id=session.session_id,
                node_id=root_node.node_id,
                event_type="session.started",
                payload={
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "mode": session.mode.value,
                    "difficulty": difficulty.value,
                    "branch_width": branch_width,
                },
            )
        )

        nodes: dict[UUID, SearchNode] = {root_node.node_id: root_node}
        posteriors: dict[UUID, NodePosterior] = {
            root_node.node_id: NodePosterior(node_id=root_node.node_id)
        }
        children_by_parent: dict[UUID, list[UUID]] = {root_node.node_id: []}
        breaker = StagnationCircuitBreaker(
            window_k=caps.stagnation_window_k,
            epsilon=self._config.session.stagnation_epsilon,
        )

        return await self._execute_loop(
            session=session,
            task=task_with_session_id,
            budget=budget,
            breaker=breaker,
            root_id=root_node.node_id,
            nodes=nodes,
            posteriors=posteriors,
            children_by_parent=children_by_parent,
            branch_width=branch_width,
            force_widen=False,
            escalate=False,
            initial_oracle_solved=False,
        )

    async def resume(
        self,
        session_id: UUID,
        *,
        add_usd: float = 0.0,
        add_minutes: float = 0.0,
        add_tokens: int = 0,
        add_iterations: int = 0,
        widen: bool = False,
        escalate: bool = False,
    ) -> RunResult:
        """Resume an existing paused session with optional budget extension/steering."""
        existing = await self._store.get_session(session_id)
        if existing is None:
            raise SessionNotFoundError(str(session_id))

        session = await self._store.extend_session_budget(
            session_id,
            add_usd=add_usd,
            add_tokens=add_tokens,
            add_minutes=add_minutes,
            add_iterations=add_iterations,
            clear_pause_requested=True,
        )
        session = await self._store.update_session_status(
            session_id,
            SessionStatus.RUNNING,
            stop_reason=None,
        )

        caps = SessionCaps(
            max_usd_budget=session.max_usd_budget,
            max_total_tokens=session.max_total_tokens,
            max_wall_clock_minutes=session.max_wall_clock_minutes,
            max_iterations=session.max_iterations,
            stagnation_window_k=session.stagnation_window_k,
        )
        budget = BudgetController(
            caps,
            mode=session.mode,
            initial_tokens=session.spent_tokens,
            initial_thought_tokens=session.spent_thought_tokens,
            initial_usd=session.spent_usd,
            initial_active_seconds=session.active_compute_seconds,
            initial_iterations=session.iterations_completed,
        )

        all_nodes = await self._store.list_session_nodes(session_id)
        if not all_nodes:
            raise RuntimeError(f"Session {session_id} has no persisted search nodes.")

        nodes: dict[UUID, SearchNode] = {n.node_id: n for n in all_nodes}
        children_by_parent: dict[UUID, list[UUID]] = {n.node_id: [] for n in all_nodes}
        root_id: UUID | None = None
        posteriors: dict[UUID, NodePosterior] = {}
        oracle_solved = False

        for node in all_nodes:
            if node.parent_id is None and root_id is None:
                root_id = node.node_id
            elif node.parent_id is not None and node.parent_id in children_by_parent:
                children_by_parent[node.parent_id].append(node.node_id)

            posteriors[node.node_id] = await self._store.get_posterior(node.node_id)
            if (
                node.grounding is not None
                and node.grounding.passed_all
                and not node.grounding.protected_path_violation
            ):
                oracle_solved = True

        if root_id is None:
            root_id = all_nodes[0].node_id

        difficulty = session.difficulty_tier or DifficultyTier.MEDIUM
        branch_width = _branch_width_for_difficulty(self._config, difficulty)
        breaker = StagnationCircuitBreaker(
            window_k=session.stagnation_window_k,
            epsilon=self._config.session.stagnation_epsilon,
        )

        await self._record_event(
            SessionEvent(
                session_id=session_id,
                node_id=root_id,
                event_type="session.resumed",
                payload={
                    "add_usd": add_usd,
                    "add_minutes": add_minutes,
                    "add_tokens": add_tokens,
                    "add_iterations": add_iterations,
                    "widen": widen,
                    "escalate": escalate,
                },
            )
        )

        resumed_task = replace(
            session.task_spec,
            metadata={**session.task_spec.metadata, "session_id": str(session_id)},
        )
        return await self._execute_loop(
            session=session,
            task=resumed_task,
            budget=budget,
            breaker=breaker,
            root_id=root_id,
            nodes=nodes,
            posteriors=posteriors,
            children_by_parent=children_by_parent,
            branch_width=branch_width,
            force_widen=widen,
            escalate=escalate,
            initial_oracle_solved=oracle_solved,
        )

    def _build_result(
        self,
        *,
        session_id: UUID,
        task_id: str,
        solved: bool,
        oracle_solved: bool,
        stop_reason: str,
        nodes: dict[UUID, SearchNode],
        best_node: SearchNode | None,
        budget: BudgetController,
    ) -> RunResult:
        snap = budget.snapshot()
        return RunResult(
            session_id=session_id,
            task_id=task_id,
            solved=solved,
            stop_reason=stop_reason,
            best_node=best_node,
            total_nodes=len(nodes),
            total_tokens=snap.total_tokens,
            thought_tokens=snap.thought_tokens,
            total_usd=snap.total_usd,
            active_compute_seconds=snap.active_compute_seconds,
            oracle_solved=oracle_solved,
        )

    async def _expand_candidates(
        self,
        *,
        task: TaskSpec,
        parent_node: SearchNode,
        decision: SelectionDecision,
        shared_prefix: str,
        node_context: str,
        hints: Sequence[SessionHint],
        retrieved_lessons: Sequence[FailureLesson],
        branch_width: int,
        escalate: bool,
        budget: BudgetController,
    ) -> tuple[list[tuple[str, ModelResponse]], bool]:
        """Dispatch GEN fan-out or CONT single refinement (with optional escalation)."""
        can_escalate = escalate and budget.has_escalation_headroom()

        if decision.action == TreeAction.GEN:
            requests = self._router.build_gen_requests(
                task,
                node_context,
                branch_width=branch_width,
                failure_lessons=retrieved_lessons,
                hints=hints,
                node_id=parent_node.node_id,
            )
            used_escalate = False
            if can_escalate:
                try:
                    esc_requests: list[ModelRequest] = []
                    for req in requests:
                        esc_req = self._router.build_request(
                            Role.ESCALATION_WORKER,
                            req.prompt,
                            shared_prefix=req.shared_prefix,
                            node_id=parent_node.node_id,
                            allow_escalation=True,
                        )
                        esc_requests.append(replace(esc_req, metadata=dict(req.metadata)))
                    requests = esc_requests
                    used_escalate = True
                except EscalationBlockedError:
                    used_escalate = False

            responses = await self._router.fan_out(requests)
            paired: list[tuple[str, ModelResponse]] = []
            for idx, (req, resp) in enumerate(zip(requests, responses, strict=True)):
                tag = str(
                    req.metadata.get("strategy_tag")
                    or DEFAULT_STRATEGY_TEMPLATES[idx % len(DEFAULT_STRATEGY_TEMPLATES)].tag
                )
                paired.append((tag, resp))
            return paired, used_escalate

        cont_lines = [
            "Refine and fix the candidate solution below based on its verification feedback.",
            "",
            node_context,
        ]
        if retrieved_lessons:
            cont_lines.append("")
            cont_lines.append("Known Failure Lessons to Avoid:")
            for lesson in retrieved_lessons:
                cont_lines.append(
                    f"- [{lesson.error_signature}] {lesson.hypothesis} -> "
                    f"{lesson.root_cause_lesson}"
                )
        cont_prompt = "\n".join(cont_lines)

        used_escalate = False
        if can_escalate:
            try:
                resp = await self._router.invoke(
                    Role.ESCALATION_WORKER,
                    cont_prompt,
                    shared_prefix=shared_prefix,
                    node_id=parent_node.node_id,
                    allow_escalation=True,
                )
                used_escalate = True
            except EscalationBlockedError:
                resp = await self._router.invoke(
                    Role.EXPANDER,
                    cont_prompt,
                    shared_prefix=shared_prefix,
                    node_id=parent_node.node_id,
                )
        else:
            resp = await self._router.invoke(
                Role.EXPANDER,
                cont_prompt,
                shared_prefix=shared_prefix,
                node_id=parent_node.node_id,
            )

        tag = parent_node.strategy_tag if parent_node.strategy_tag != "root" else "refinement"
        return [(tag, resp)], used_escalate

    async def _execute_loop(
        self,
        *,
        session: SessionRecord,
        task: TaskSpec,
        budget: BudgetController,
        breaker: StagnationCircuitBreaker,
        root_id: UUID,
        nodes: dict[UUID, SearchNode],
        posteriors: dict[UUID, NodePosterior],
        children_by_parent: dict[UUID, list[UUID]],
        branch_width: int,
        force_widen: bool,
        escalate: bool,
        initial_oracle_solved: bool,
    ) -> RunResult:
        session_id = session.session_id
        oracle_solved = initial_oracle_solved
        next_force_widen = force_widen

        while True:
            overall_best = _best_node_from_map(nodes)
            overall_best_id = overall_best.node_id if overall_best is not None else None

            if await self._store.is_pause_requested(session_id):
                await self._store.update_session_status(
                    session_id,
                    SessionStatus.PAUSED_USER,
                    stop_reason="paused_user",
                    best_node_id=overall_best_id,
                )
                await self._record_event(
                    SessionEvent(
                        session_id=session_id,
                        node_id=overall_best_id,
                        event_type="session.paused_user",
                        payload={"reason": "pause_requested"},
                    )
                )
                return self._build_result(
                    session_id=session_id,
                    task_id=task.task_id,
                    solved=False,
                    oracle_solved=oracle_solved,
                    stop_reason="paused_user",
                    nodes=nodes,
                    best_node=overall_best,
                    budget=budget,
                )

            budget_snap = budget.snapshot()
            if budget_snap.exhausted:
                stop_reason = budget_snap.stop_reason or "budget_exhausted"
                await self._store.update_session_status(
                    session_id,
                    SessionStatus.PAUSED_BUDGET,
                    stop_reason=stop_reason,
                    best_node_id=overall_best_id,
                )
                await self._record_event(
                    SessionEvent(
                        session_id=session_id,
                        node_id=overall_best_id,
                        event_type="session.paused_budget",
                        payload={
                            "stop_reason": stop_reason,
                            "total_usd": budget_snap.total_usd,
                            "total_tokens": budget_snap.total_tokens,
                            "iterations": budget_snap.iterations,
                        },
                    )
                )
                return self._build_result(
                    session_id=session_id,
                    task_id=task.task_id,
                    solved=False,
                    oracle_solved=oracle_solved,
                    stop_reason=stop_reason,
                    nodes=nodes,
                    best_node=overall_best,
                    budget=budget,
                )

            if next_force_widen:
                next_force_widen = False
                target_id = root_id
                if nodes[root_id].status is not NodeStatus.OPEN:
                    open_nodes = [n for n in nodes.values() if n.status is NodeStatus.OPEN]
                    if not open_nodes:
                        await self._store.update_session_status(
                            session_id,
                            SessionStatus.STOPPED,
                            stop_reason="tree_exhausted",
                            best_node_id=overall_best_id,
                        )
                        return self._build_result(
                            session_id=session_id,
                            task_id=task.task_id,
                            solved=False,
                            oracle_solved=oracle_solved,
                            stop_reason="tree_exhausted",
                            nodes=nodes,
                            best_node=overall_best,
                            budget=budget,
                        )
                    target_id = open_nodes[0].node_id
                decision = SelectionDecision(
                    action=TreeAction.GEN,
                    target_node_id=target_id,
                    sampled_score=1.0,
                    path=(target_id,),
                )
            else:
                decision = self._selector.select(root_id, nodes, posteriors, children_by_parent)

            iter_start = time.monotonic()
            parent_node = nodes[decision.target_node_id]

            hints = await self._store.list_hints(session_id)
            shared_prefix = build_stable_prompt_prefix(task, hints)
            node_context = _build_node_context(parent_node, hints)

            query_parts = [task.prompt, parent_node.hypothesis]
            if parent_node.grounding is not None and parent_node.grounding.error_excerpt:
                query_parts.append(parent_node.grounding.error_excerpt)
            query_vec = await self._embeddings.embed(
                "\n".join(p for p in query_parts if p),
                EmbeddingTask.QUERY,
            )
            lesson_matches = await self._failure_ledger.query_similar(
                session_id,
                task.domain,
                query_vec,
                top_k=5,
            )
            retrieved_lessons = [m.lesson for m in lesson_matches]

            expanded, used_escalate = await self._expand_candidates(
                task=task,
                parent_node=parent_node,
                decision=decision,
                shared_prefix=shared_prefix,
                node_context=node_context,
                hints=hints,
                retrieved_lessons=retrieved_lessons,
                branch_width=branch_width,
                escalate=escalate,
                budget=budget,
            )

            iter_usage: list[UsageRecord] = []
            evaluated: list[tuple[SearchNode, GroundingSignal, str]] = []
            rendered_by_id: dict[UUID, str] = {}

            for strategy_tag, resp in expanded:
                budget.record_usage(resp.usage)
                iter_usage.append(resp.usage)
                output = _parse_model_output(resp.text, default_strategy=strategy_tag)

                env = await self._adapter.isolate_env(parent_node.state_ref)
                try:
                    child_state = await self._adapter.apply_candidate(env, output)
                    signal = await self._adapter.verify_deterministic(env, child_state)
                    rendered_diff = await self._adapter.render_for_critic(
                        parent_node.state_ref,
                        child_state,
                        signal,
                    )
                finally:
                    await self._adapter.release_env(env)

                origin = (
                    ActionOrigin.ESCALATE
                    if used_escalate
                    else (
                        ActionOrigin.GEN
                        if decision.action == TreeAction.GEN
                        else ActionOrigin.CONT
                    )
                )
                child_status = (
                    NodeStatus.DEAD_END if signal.protected_path_violation else NodeStatus.OPEN
                )
                child_node = SearchNode(
                    session_id=session_id,
                    parent_id=parent_node.node_id,
                    depth=parent_node.depth + 1,
                    state_ref=child_state,
                    hypothesis=output.hypothesis,
                    strategy_tag=output.strategy_tag,
                    action_origin=origin,
                    status=child_status,
                    distilled_summary=_format_distilled_summary(output, signal),
                    diff_stat=signal.diff_stat or DiffStat(),
                    grounding=signal,
                    tokens_spent=resp.usage.total_tokens,
                )
                evaluated.append((child_node, signal, rendered_diff))
                rendered_by_id[child_node.node_id] = rendered_diff

            passing, failing = Tier0Ranker.partition_passing(
                [(node, sig) for node, sig, _ in evaluated]
            )
            crit_decision: ArbiterDecision | None = None

            if passing:
                oracle_solved = True
                passing_nodes = [node for node, _ in passing]
                probe_evidence: list[ProbeEvidence] | None = None
                if len(passing_nodes) >= 2:
                    probe_evidence = await self._probe_verifier.gather_evidence(
                        task.prompt,
                        passing_nodes,
                        shared_prefix=shared_prefix,
                    )
                    for u in self._probe_verifier.last_usage:
                        budget.record_usage(u)
                        iter_usage.append(u)

                arb_input = [(n, s, rendered_by_id[n.node_id]) for n, s in passing]
                arb_decision = await self._arbiter.audit_passing_candidates(
                    task.prompt,
                    arb_input,
                    probe_evidence=probe_evidence,
                    rubric_criteria=task.rubric_criteria,
                    shared_prefix=shared_prefix,
                )
                for u in arb_decision.usage_records:
                    budget.record_usage(u)
                    iter_usage.append(u)

                for child_node, _, _ in evaluated:
                    if child_node.node_id in arb_decision.reward_scores:
                        child_node.critic_score = arb_decision.reward_scores[child_node.node_id]

                if arb_decision.accepted and arb_decision.selected_node_id is not None:
                    winner_id = arb_decision.selected_node_id
                    for child_node, _, _ in evaluated:
                        if child_node.node_id == winner_id:
                            child_node.status = NodeStatus.VERIFIED
                            if child_node.critic_score is None:
                                child_node.critic_score = 1.0
                        persisted = await self._store.add_node(child_node)
                        nodes[persisted.node_id] = persisted
                        posteriors[persisted.node_id] = NodePosterior(node_id=persisted.node_id)
                        children_by_parent.setdefault(parent_node.node_id, []).append(
                            persisted.node_id
                        )
                        children_by_parent.setdefault(persisted.node_id, [])

                    backprop_updates = self._selector.backpropagate_path(
                        decision.path,
                        decision.action,
                        1.0,
                        posteriors,
                    )
                    for anc_id, _ in backprop_updates[:-1]:
                        await self._store.update_cont_posterior(anc_id, 1.0)

                    elapsed = max(0.0, time.monotonic() - iter_start)
                    budget.record_iteration()
                    budget.add_active_compute_seconds(elapsed)

                    solved_event = SessionEvent(
                        session_id=session_id,
                        node_id=winner_id,
                        event_type="session.solved",
                        payload={
                            "rationale": arb_decision.rationale,
                            "oracle_solved": True,
                            "iteration": budget.snapshot().iterations,
                        },
                    )
                    await self._store.checkpoint_step(
                        StepCheckpoint(
                            session_id=session_id,
                            node_id=winner_id,
                            status=NodeStatus.VERIFIED,
                            critic_score=nodes[winner_id].critic_score,
                            visit_count_delta=1,
                            posterior_action=(
                                "gen" if decision.action == TreeAction.GEN else "cont"
                            ),
                            posterior_target_node_id=decision.path[-1],
                            posterior_reward=1.0,
                            usage_records=tuple(iter_usage),
                            events=(solved_event,),
                            active_compute_seconds_delta=elapsed,
                            increment_iteration=True,
                            best_node_id=winner_id,
                        )
                    )
                    await self._emit_to_sink(solved_event)
                    await self._store.update_session_status(
                        session_id,
                        SessionStatus.SOLVED,
                        stop_reason="solved",
                        best_node_id=winner_id,
                    )
                    return self._build_result(
                        session_id=session_id,
                        task_id=task.task_id,
                        solved=True,
                        oracle_solved=True,
                        stop_reason="solved",
                        nodes=nodes,
                        best_node=nodes[winner_id],
                        budget=budget,
                    )

                passing_ids = {n.node_id for n, _ in passing}
                for child_node, _, _ in evaluated:
                    if child_node.node_id in passing_ids:
                        child_node.status = NodeStatus.DEAD_END
                raw_lessons: list[FailureLesson] = list(arb_decision.extracted_lessons)
                if failing:
                    top_failing = Tier0Ranker.top_k_for_critic(failing, k=3)
                    crit_input = [(n, s, rendered_by_id[n.node_id]) for n, s in top_failing]
                    crit_decision = await self._arbiter.score_partial_failures(
                        task.prompt,
                        crit_input,
                        rubric_criteria=task.rubric_criteria,
                        shared_prefix=shared_prefix,
                    )
                    for u in crit_decision.usage_records:
                        budget.record_usage(u)
                        iter_usage.append(u)
                    raw_lessons.extend(crit_decision.extracted_lessons)
                    for child_node, _, _ in evaluated:
                        if child_node.node_id in crit_decision.reward_scores:
                            child_node.critic_score = crit_decision.reward_scores[
                                child_node.node_id
                            ]
                reward = 0.0
            else:
                top_failing = Tier0Ranker.top_k_for_critic(failing, k=3)
                raw_lessons = []
                if top_failing:
                    crit_input = [(n, s, rendered_by_id[n.node_id]) for n, s in top_failing]
                    crit_decision = await self._arbiter.score_partial_failures(
                        task.prompt,
                        crit_input,
                        rubric_criteria=task.rubric_criteria,
                        shared_prefix=shared_prefix,
                    )
                    for u in crit_decision.usage_records:
                        budget.record_usage(u)
                        iter_usage.append(u)
                    raw_lessons.extend(crit_decision.extracted_lessons)
                    for child_node, _, _ in evaluated:
                        if child_node.node_id in crit_decision.reward_scores:
                            child_node.critic_score = crit_decision.reward_scores[
                                child_node.node_id
                            ]

                if crit_decision is not None and crit_decision.reward_scores:
                    reward = max(crit_decision.reward_scores.values())
                elif failing:
                    eligible_failing = [
                        sig for _, sig in failing if not sig.protected_path_violation
                    ]
                    if eligible_failing:
                        reward = max(
                            min(max(sig.deterministic_score, 0.0), 1.0)
                            for sig in eligible_failing
                        )
                    else:
                        reward = 0.0
                else:
                    reward = 0.0

            for child_node, _, _ in evaluated:
                persisted = await self._store.add_node(child_node)
                nodes[persisted.node_id] = persisted
                posteriors[persisted.node_id] = NodePosterior(node_id=persisted.node_id)
                children_by_parent.setdefault(parent_node.node_id, []).append(persisted.node_id)
                children_by_parent.setdefault(persisted.node_id, [])

            embedded_lessons = await self._embed_lessons(
                raw_lessons,
                session_id=session_id,
                domain=task.domain,
                valid_node_ids=set(nodes.keys()),
            )

            backprop_updates = self._selector.backpropagate_path(
                decision.path,
                decision.action,
                reward,
                posteriors,
            )
            for anc_id, _ in backprop_updates[:-1]:
                await self._store.update_cont_posterior(anc_id, reward)

            eligible_evaluated = [
                item for item in evaluated if not item[1].protected_path_violation
            ]
            if eligible_evaluated:
                iter_best_node, iter_best_sig, _ = max(
                    eligible_evaluated,
                    key=lambda item: item[1].rank_key(),
                )
                iter_best_stage = iter_best_sig.stage_reached
                iter_best_passed_checks = iter_best_sig.passed_checks
                iter_best_score = iter_best_sig.deterministic_score
            else:
                iter_best_node, iter_best_sig, _ = max(
                    evaluated,
                    key=lambda item: item[1].rank_key(),
                )
                iter_best_stage = VerificationStage.PATCH_FAILED
                iter_best_passed_checks = 0
                iter_best_score = 0.0
            if parent_node.node_id != root_id:
                parent_sig = parent_node.grounding
                improved_over_parent = bool(eligible_evaluated) and (
                    parent_sig is None
                    or iter_best_sig.rank_key() > parent_sig.rank_key()
                )
                parent_node.stagnation_count = (
                    0 if improved_over_parent else parent_node.stagnation_count + 1
                )

            overall_best = _best_node_from_map(nodes)
            overall_best_id = overall_best.node_id if overall_best is not None else None

            elapsed = max(0.0, time.monotonic() - iter_start)
            budget.record_iteration()
            budget.add_active_compute_seconds(elapsed)

            iter_event = SessionEvent(
                session_id=session_id,
                node_id=iter_best_node.node_id,
                event_type="iteration.completed",
                payload={
                    "iteration": budget.snapshot().iterations,
                    "action": decision.action.value,
                    "reward": reward,
                    "best_stage": iter_best_stage.value,
                    "best_score": iter_best_score,
                    "oracle_solved": oracle_solved,
                },
            )
            await self._store.checkpoint_step(
                StepCheckpoint(
                    session_id=session_id,
                    node_id=parent_node.node_id,
                    stagnation_count=parent_node.stagnation_count,
                    visit_count_delta=1,
                    posterior_action="gen" if decision.action == TreeAction.GEN else "cont",
                    posterior_target_node_id=decision.path[-1],
                    posterior_reward=reward,
                    usage_records=tuple(iter_usage),
                    failure_lessons=embedded_lessons,
                    events=(iter_event,),
                    active_compute_seconds_delta=elapsed,
                    increment_iteration=True,
                    best_node_id=overall_best_id,
                )
            )
            await self._emit_to_sink(iter_event)

            for prune_id in self._selector.prune_candidates(list(nodes.values())):
                if prune_id == root_id:
                    continue
                if nodes[prune_id].status is not NodeStatus.OPEN:
                    continue
                pruned_ids = await self._store.prune_subtree(prune_id)
                for pid in pruned_ids:
                    if pid in nodes:
                        nodes[pid].status = NodeStatus.PRUNED

            sig_tuple = tuple(
                dict.fromkeys(sig.error_signature for _, sig, _ in evaluated if sig.error_signature)
            )
            cb_state = breaker.observe(
                IterationSignal(
                    stage_reached=iter_best_stage,
                    passed_checks=iter_best_passed_checks,
                    error_signatures=sig_tuple,
                    best_score=iter_best_score,
                )
            )
            if cb_state.tripped:
                await self._store.update_session_status(
                    session_id,
                    SessionStatus.PAUSED_STAGNATION,
                    stop_reason="paused_stagnation",
                    best_node_id=overall_best_id,
                )
                await self._record_event(
                    SessionEvent(
                        session_id=session_id,
                        node_id=overall_best_id,
                        event_type="session.paused_stagnation",
                        payload={
                            "stagnant_iterations": cb_state.stagnant_iterations,
                            "window_k": cb_state.window_k,
                            "best_stage": (
                                cb_state.best_stage.value
                                if cb_state.best_stage is not None
                                else None
                            ),
                            "best_score": cb_state.best_score,
                            "options": list(_PAUSE_OPTIONS),
                        },
                    )
                )
                return self._build_result(
                    session_id=session_id,
                    task_id=task.task_id,
                    solved=False,
                    oracle_solved=oracle_solved,
                    stop_reason="paused_stagnation",
                    nodes=nodes,
                    best_node=overall_best,
                    budget=budget,
                )
