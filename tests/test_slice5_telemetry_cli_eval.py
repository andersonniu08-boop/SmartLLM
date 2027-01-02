"""Blind Gate 5 tests for Slice 5: telemetry, orchestrator, steering CLI, and eval harness."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from smartllm.config import SmartLLMConfig, preset_config
from smartllm.core.ab_mcts import ABMCTSSelector
from smartllm.core.budget import (
    BudgetController,
    IterationSignal,
    StagnationCircuitBreaker,
)
from smartllm.core.orchestrator import Orchestrator, RubricRequiredError
from smartllm.core.router import EffortRouter
from smartllm.eval.harness import BaselineKind, BenchmarkHarness, BenchmarkSummary
from smartllm.interface.cli import build_parser, main, run_cli_async
from smartllm.interface.events import JsonlEventSink
from smartllm.interface.telemetry import (
    TelemetrySnapshot,
    build_telemetry_snapshot,
    render_telemetry,
)
from smartllm.memory.models import (
    FailureLessonMatch,
    NodeNotFoundError,
    SessionCaps,
    SessionNotFoundError,
    StepCheckpoint,
)
from smartllm.providers.base import ModelClient, ModelRequest
from smartllm.types import (
    DifficultyTier,
    EconomicMode,
    EnvHandle,
    FailureLesson,
    GroundingSignal,
    ModelOutput,
    NodePosterior,
    NodeStatus,
    ProbeInput,
    ProbeResult,
    Role,
    RoleSlot,
    RubricCriterion,
    RunResult,
    SearchNode,
    SessionEvent,
    SessionHint,
    SessionRecord,
    SessionStatus,
    StateRef,
    TaskSpec,
    UsageRecord,
    VerificationStage,
)
from tests.fakes import MockEmbeddingClient, MockModelClient

# ---------------------------------------------------------------------------
# In-memory SearchStore + FailureLedger + DomainAdapter fakes for unit tests
# ---------------------------------------------------------------------------


class _InMemorySearchStore:
    """In-memory SearchStore + FailureLedger implementing the frozen Slice 1 protocols."""

    def __init__(self) -> None:
        self.sessions: dict[UUID, SessionRecord] = {}
        self.nodes: dict[UUID, SearchNode] = {}
        self.posteriors: dict[UUID, NodePosterior] = {}
        self.hints: dict[UUID, list[SessionHint]] = {}
        self.usage: dict[UUID, list[UsageRecord]] = {}
        self.events: dict[UUID, list[SessionEvent]] = {}
        self.lessons: dict[tuple[UUID, str, str], FailureLesson] = {}
        self.init_dims: list[int] = []
        self._seq = 0

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def init_schema(self, *, embedding_dim: int = 768) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self.init_dims.append(embedding_dim)

    async def create_session(
        self,
        task: TaskSpec,
        caps: SessionCaps,
        *,
        mode: EconomicMode = EconomicMode.METERED_API,
        rubric_criteria: tuple[RubricCriterion, ...] = (),
        difficulty: DifficultyTier | None = None,
    ) -> SessionRecord:
        rec = SessionRecord(
            task_spec=task,
            mode=mode,
            rubric_criteria=rubric_criteria,
            difficulty_tier=difficulty,
            max_usd_budget=caps.max_usd_budget,
            max_total_tokens=caps.max_total_tokens,
            max_wall_clock_minutes=caps.max_wall_clock_minutes,
            max_iterations=caps.max_iterations,
            stagnation_window_k=caps.stagnation_window_k,
        )
        self.sessions[rec.session_id] = rec
        self.hints[rec.session_id] = []
        self.usage[rec.session_id] = []
        self.events[rec.session_id] = []
        return rec

    async def get_session(self, session_id: UUID) -> SessionRecord | None:
        return self.sessions.get(session_id)

    async def update_session_status(
        self,
        session_id: UUID,
        status: SessionStatus,
        *,
        stop_reason: str | None = None,
        best_node_id: UUID | None = None,
    ) -> SessionRecord:
        rec = self.sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(str(session_id))
        rec.status = status
        if stop_reason is not None:
            rec.stop_reason = stop_reason
        if best_node_id is not None:
            rec.best_node_id = best_node_id
        return rec

    async def extend_session_budget(
        self,
        session_id: UUID,
        *,
        add_usd: float = 0.0,
        add_tokens: int = 0,
        add_minutes: float = 0.0,
        add_iterations: int = 0,
        clear_pause_requested: bool = True,
    ) -> SessionRecord:
        if add_usd < 0 or add_tokens < 0 or add_minutes < 0 or add_iterations < 0:
            raise ValueError("Budget extension deltas must be non-negative")
        rec = self.sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(str(session_id))
        rec.max_usd_budget += add_usd
        rec.max_total_tokens += add_tokens
        rec.max_wall_clock_minutes += add_minutes
        rec.max_iterations += add_iterations
        if clear_pause_requested:
            rec.pause_requested = False
        return rec

    async def set_pause_requested(self, session_id: UUID, requested: bool) -> None:
        rec = self.sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(str(session_id))
        rec.pause_requested = requested

    async def is_pause_requested(self, session_id: UUID) -> bool:
        rec = self.sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(str(session_id))
        return rec.pause_requested

    async def add_node(self, node: SearchNode) -> SearchNode:
        self.nodes[node.node_id] = node
        self.posteriors.setdefault(node.node_id, NodePosterior(node_id=node.node_id))
        return node

    async def get_node(self, node_id: UUID) -> SearchNode | None:
        return self.nodes.get(node_id)

    async def list_children(self, parent_id: UUID) -> list[SearchNode]:
        return [n for n in self.nodes.values() if n.parent_id == parent_id]

    async def list_session_nodes(self, session_id: UUID) -> list[SearchNode]:
        return [n for n in self.nodes.values() if n.session_id == session_id]

    async def prune_subtree(self, node_id: UUID) -> list[UUID]:
        if node_id not in self.nodes:
            raise NodeNotFoundError(str(node_id))
        pruned: list[UUID] = []
        queue = [node_id]
        while queue:
            cur = queue.pop(0)
            node = self.nodes[cur]
            node.status = NodeStatus.PRUNED
            pruned.append(cur)
            for child in self.nodes.values():
                if child.parent_id == cur:
                    queue.append(child.node_id)
        return pruned

    async def checkpoint_step(self, checkpoint: StepCheckpoint) -> SessionRecord:
        rec = self.sessions.get(checkpoint.session_id)
        if rec is None:
            raise SessionNotFoundError(str(checkpoint.session_id))
        if checkpoint.node is not None:
            await self.add_node(checkpoint.node)
        target_node = self.nodes.get(checkpoint.node_id)
        if target_node is None:
            raise NodeNotFoundError(str(checkpoint.node_id))
        if checkpoint.status is not None:
            target_node.status = checkpoint.status
        if checkpoint.grounding is not None:
            target_node.grounding = checkpoint.grounding
        if checkpoint.critic_score is not None:
            target_node.critic_score = checkpoint.critic_score
        if checkpoint.distilled_summary is not None:
            target_node.distilled_summary = checkpoint.distilled_summary
        if checkpoint.stagnation_count is not None:
            target_node.stagnation_count = checkpoint.stagnation_count
        target_node.visit_count += checkpoint.visit_count_delta
        if checkpoint.posterior_action and checkpoint.posterior_target_node_id:
            if checkpoint.posterior_reward is None:
                raise ValueError("posterior_reward required")
            if checkpoint.posterior_action == "gen":
                await self.update_gen_posterior(
                    checkpoint.posterior_target_node_id, checkpoint.posterior_reward
                )
            else:
                await self.update_cont_posterior(
                    checkpoint.posterior_target_node_id, checkpoint.posterior_reward
                )
        for u in checkpoint.usage_records:
            await self.record_usage(checkpoint.session_id, u)
            target_node.tokens_spent += u.total_tokens
        for lesson in checkpoint.failure_lessons:
            await self.upsert_lesson(lesson)
        for ev in checkpoint.events:
            await self.append_event(ev)
        rec.active_compute_seconds += checkpoint.active_compute_seconds_delta
        if checkpoint.increment_iteration:
            rec.iterations_completed += 1
        if checkpoint.best_node_id is not None:
            rec.best_node_id = checkpoint.best_node_id
        return rec

    async def get_posterior(self, node_id: UUID) -> NodePosterior:
        if node_id not in self.posteriors:
            raise NodeNotFoundError(str(node_id))
        return self.posteriors[node_id]

    async def update_gen_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        post = await self.get_posterior(node_id)
        post.update_gen(reward)
        return post

    async def update_cont_posterior(self, node_id: UUID, reward: float) -> NodePosterior:
        post = await self.get_posterior(node_id)
        post.update_cont(reward)
        return post

    async def add_hint(
        self, session_id: UUID, guidance: str, *, node_id: UUID | None = None
    ) -> SessionHint:
        if session_id not in self.sessions:
            raise SessionNotFoundError(str(session_id))
        hint = SessionHint(session_id=session_id, guidance=guidance, node_id=node_id)
        self.hints[session_id].append(hint)
        return hint

    async def list_hints(
        self, session_id: UUID, *, node_id: UUID | None = None
    ) -> list[SessionHint]:
        hints = self.hints.get(session_id, [])
        if node_id is None:
            return list(hints)
        return [h for h in hints if h.node_id is None or h.node_id == node_id]

    async def record_usage(self, session_id: UUID, usage: UsageRecord) -> None:
        rec = self.sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(str(session_id))
        self.usage[session_id].append(usage)
        rec.spent_tokens += usage.total_tokens
        rec.spent_thought_tokens += usage.thought_tokens
        rec.spent_usd += usage.usd_cost

    async def list_usage(self, session_id: UUID) -> list[UsageRecord]:
        return list(self.usage.get(session_id, []))

    async def append_event(self, event: SessionEvent) -> SessionEvent:
        if event.session_id not in self.sessions:
            raise SessionNotFoundError(str(event.session_id))
        self._seq += 1
        persisted = SessionEvent(
            session_id=event.session_id,
            node_id=event.node_id,
            seq_id=self._seq,
            event_type=event.event_type,
            timestamp=event.timestamp,
            payload=event.payload,
        )
        self.events[event.session_id].append(persisted)
        return persisted

    async def list_events(
        self, session_id: UUID, *, after_seq_id: int = 0, limit: int = 100
    ) -> list[SessionEvent]:
        evs = [e for e in self.events.get(session_id, []) if (e.seq_id or 0) > after_seq_id]
        return evs[:limit]

    async def upsert_lesson(self, lesson: FailureLesson) -> FailureLesson:
        key = (lesson.session_id, lesson.domain, lesson.error_signature)
        existing = self.lessons.get(key)
        if existing is None:
            self.lessons[key] = lesson
            return lesson
        merged = FailureLesson(
            session_id=lesson.session_id,
            domain=lesson.domain,
            hypothesis=lesson.hypothesis,
            error_signature=lesson.error_signature,
            root_cause_lesson=lesson.root_cause_lesson,
            embedding_model=lesson.embedding_model,
            embedding=lesson.embedding,
            lesson_id=existing.lesson_id,
            occurrence_count=existing.occurrence_count + lesson.occurrence_count,
            node_ids=tuple(dict.fromkeys([*existing.node_ids, *lesson.node_ids])),
        )
        self.lessons[key] = merged
        return merged

    async def query_similar(
        self,
        session_id: UUID,
        domain: str,
        query_embedding: tuple[float, ...],
        *,
        top_k: int = 5,
    ) -> list[FailureLessonMatch]:
        matches: list[FailureLessonMatch] = []
        for lesson in self.lessons.values():
            if lesson.session_id != session_id or lesson.domain != domain:
                continue
            dot = sum(a * b for a, b in zip(query_embedding, lesson.embedding, strict=False))
            dist = max(0.0, 1.0 - dot)
            matches.append(FailureLessonMatch(lesson=lesson, cosine_distance=dist))
        matches.sort(key=lambda m: m.cosine_distance)
        return matches[:top_k]


class _FakeDomainAdapter:
    """Configurable DomainAdapter fake tracking sandbox lifecycle."""

    def __init__(
        self,
        *,
        has_deterministic_tier0: bool = True,
        verify_fn: Callable[[StateRef], GroundingSignal] | None = None,
        raise_on_apply: bool = False,
        raise_on_verify: bool = False,
    ) -> None:
        self._has_tier0 = has_deterministic_tier0
        self._verify_fn = verify_fn
        self._raise_on_apply = raise_on_apply
        self._raise_on_verify = raise_on_verify
        self.active_envs: set[str] = set()
        self.released_count = 0
        self._counter = 0

    @property
    def domain_name(self) -> str:
        return "code_git" if self._has_tier0 else "open_ended"

    @property
    def has_deterministic_tier0(self) -> bool:
        return self._has_tier0

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
        return StateRef(ref_id="root-ref", domain=self.domain_name)

    async def isolate_env(self, state: StateRef) -> EnvHandle:
        self._counter += 1
        eid = f"env-{self._counter}"
        self.active_envs.add(eid)
        return EnvHandle(env_id=eid, workdir=f"/tmp/{eid}", state_ref=state)

    async def release_env(self, env: EnvHandle) -> None:
        self.released_count += 1
        self.active_envs.discard(env.env_id)

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
        if self._raise_on_apply:
            raise RuntimeError("Simulated apply failure")
        tag = output.raw_text.strip()[:24] or "empty"
        self._counter += 1
        return StateRef(
            ref_id=f"ref-{self._counter}",
            domain=self.domain_name,
            metadata={"patch": tag, "raw": output.raw_text},
        )

    async def verify_deterministic(self, env: EnvHandle, state: StateRef) -> GroundingSignal:
        if self._raise_on_verify:
            raise RuntimeError("Simulated verify failure")
        if self._verify_fn is not None:
            return self._verify_fn(state)
        raw = str(state.metadata.get("raw", ""))
        if "GOOD_PATCH" in raw:
            return GroundingSignal(
                passed_all=True,
                stage_reached=VerificationStage.TESTS_PASSED,
                deterministic_score=1.0,
                passed_checks=2,
                total_checks=2,
                diff_lines=2,
            )
        return GroundingSignal(
            passed_all=False,
            stage_reached=VerificationStage.TESTS_FAILED,
            deterministic_score=0.4,
            passed_checks=0,
            total_checks=2,
            error_signature="sig_still_failing",
            error_excerpt="AssertionError: expected 5",
            diff_lines=2,
        )

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult:
        return ProbeResult(
            probe_id=probe.probe_id,
            candidate_node_id=uuid4(),
            exit_code=0,
            stdout="ok",
            stderr="",
        )

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str:
        return f"diff {parent.ref_id} -> {child.ref_id} ({signal.stage_reached.value})"


def _make_orchestrator(
    store: _InMemorySearchStore,
    adapter: _FakeDomainAdapter,
    mock_client: MockModelClient,
    *,
    cfg: SmartLLMConfig | None = None,
    sink: JsonlEventSink | None = None,
) -> Orchestrator:
    config = cfg or preset_config("flash_effort_split")
    caps = SessionCaps(
        max_usd_budget=config.session.max_usd_budget,
        max_total_tokens=config.session.max_total_tokens,
        max_wall_clock_minutes=config.session.max_wall_clock_minutes,
        max_iterations=config.session.max_iterations,
        stagnation_window_k=config.session.stagnation_window_k,
    )
    budget = BudgetController(caps, mode=config.session.mode)
    clients: dict[RoleSlot, ModelClient] = {slot: mock_client for slot in RoleSlot}
    router = EffortRouter(config, clients=clients, budget_controller=budget)
    embed = MockEmbeddingClient(dim=16)
    return Orchestrator(
        config=config,
        store=store,
        failure_ledger=store,
        adapter=adapter,
        router=router,
        embeddings=embed,
        selector=ABMCTSSelector(),
        event_sink=sink,
    )


# ---------------------------------------------------------------------------
# 1. Telemetry (Slice 5a)
# ---------------------------------------------------------------------------


def test_telemetry_snapshot_and_render_edge_cases() -> None:
    task = TaskSpec(task_id="t-tel", domain="code_git", prompt="Fix parser")
    session = SessionRecord(
        task_spec=task,
        mode=EconomicMode.METERED_API,
        status=SessionStatus.RUNNING,
        max_usd_budget=2.0,
        max_wall_clock_minutes=30.0,
        stagnation_window_k=3,
        spent_usd=0.45,
        spent_tokens=12_000,
        spent_thought_tokens=4_000,
        active_compute_seconds=90.0,
        iterations_completed=5,
    )
    sid = session.session_id
    root = SearchNode(session_id=sid, state_ref=StateRef(ref_id="r", domain="code_git"))
    hacker = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        status=NodeStatus.OPEN,
        state_ref=StateRef(ref_id="h", domain="code_git"),
        grounding=GroundingSignal(
            passed_all=True,
            stage_reached=VerificationStage.TESTS_PASSED,
            deterministic_score=1.0,
            passed_checks=4,
            total_checks=4,
            protected_path_violation=True,
        ),
    )
    clean_best = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        status=NodeStatus.VERIFIED,
        state_ref=StateRef(ref_id="b", domain="code_git"),
        grounding=GroundingSignal(
            passed_all=False,
            stage_reached=VerificationStage.TESTS_FAILED,
            deterministic_score=0.675,
            passed_checks=2,
            total_checks=4,
        ),
    )
    pruned = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        status=NodeStatus.PRUNED,
        state_ref=StateRef(ref_id="p", domain="code_git"),
    )
    dead = SearchNode(
        session_id=sid,
        parent_id=root.node_id,
        status=NodeStatus.DEAD_END,
        state_ref=StateRef(ref_id="d", domain="code_git"),
    )

    lessons = [
        FailureLesson(
            session_id=sid,
            domain="code_git",
            hypothesis="h1",
            error_signature="s1",
            root_cause_lesson="Lesson count 1",
            embedding_model="m",
            occurrence_count=1,
        ),
        FailureLesson(
            session_id=sid,
            domain="code_git",
            hypothesis="h2",
            error_signature="s2",
            root_cause_lesson="Lesson count 5",
            embedding_model="m",
            occurrence_count=5,
        ),
        FailureLesson(
            session_id=sid,
            domain="code_git",
            hypothesis="h3",
            error_signature="s3",
            root_cause_lesson="Lesson count 3",
            embedding_model="m",
            occurrence_count=3,
        ),
    ]

    # Running with non-tripped breaker (stagnant 1/3).
    cb = StagnationCircuitBreaker(window_k=3)
    cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.675,
            error_signatures=("sig_a",),
        )
    )
    running_breaker = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.675,
            error_signatures=("sig_a",),
        )
    )
    snap = build_telemetry_snapshot(
        session,
        [root, hacker, clean_best, pruned, dead],
        lessons,
        breaker=running_breaker,
        recent_score_delta=0.125,
        max_lessons=2,
    )
    assert isinstance(snap, TelemetrySnapshot)
    assert snap.explored_nodes == 5
    assert snap.pruned_nodes == 1
    assert snap.dead_end_nodes == 1
    assert snap.verified_nodes == 1
    # Protected-path hacker MUST NOT be picked as best_node_id.
    assert snap.best_node_id == str(clean_best.node_id)
    assert snap.best_tier0_score == pytest.approx(0.675)
    assert snap.best_passed_checks == 2
    assert snap.best_total_checks == 4
    assert snap.top_lessons == ("[x5] Lesson count 5", "[x3] Lesson count 3")
    assert snap.stagnation_warning is not None
    assert "Stagnation 1/3" in snap.stagnation_warning
    assert "2 more" in snap.stagnation_warning
    assert snap.pause_options == ()

    rendered = render_telemetry(snap)
    assert str(sid) in rendered
    assert "metered_api" in rendered.lower()
    assert "$0.45" in rendered or "0.45" in rendered
    assert "4,000" in rendered or "4000" in rendered or "4.0k" in rendered
    assert "[x5] Lesson count 5" in rendered
    assert "Stagnation 1/3" in rendered

    # Paused due to stagnation -> explicit pause warning + 3 choices (a)/(b)/(c).
    session.status = SessionStatus.PAUSED_STAGNATION
    cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.675,
            error_signatures=("sig_a",),
        )
    )
    tripped_breaker = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.675,
            error_signatures=("sig_a",),
        )
    )
    paused_snap = build_telemetry_snapshot(
        session,
        [root, clean_best],
        lessons,
        breaker=tripped_breaker,
        max_lessons=0,
    )
    assert paused_snap.top_lessons == ()
    assert paused_snap.stagnation_warning is not None
    assert len(paused_snap.pause_options) == 3
    assert any("(a)" in opt for opt in paused_snap.pause_options)
    assert any("(b)" in opt for opt in paused_snap.pause_options)
    assert any("(c)" in opt for opt in paused_snap.pause_options)

    paused_text = render_telemetry(paused_snap)
    assert "(a)" in paused_text
    assert "(b)" in paused_text
    assert "(c)" in paused_text


# ---------------------------------------------------------------------------
# 2. Orchestrator Edge Cases & Error Semantics
# ---------------------------------------------------------------------------


async def test_orchestrator_upfront_rubric_gate_and_missing_resume() -> None:
    store = _InMemorySearchStore()
    adapter = _FakeDomainAdapter(has_deterministic_tier0=False)
    client = MockModelClient()
    orch = _make_orchestrator(store, adapter, client)

    # Open-ended task without rubric_criteria MUST raise RubricRequiredError
    # BEFORE creating any session or calling any model.
    task_no_rubric = TaskSpec(
        task_id="open-ended-1",
        domain="open_ended",
        prompt="Write a design memo",
    )
    with pytest.raises(RubricRequiredError):
        await orch.run(task_no_rubric)
    assert issubclass(RubricRequiredError, ValueError)
    assert len(client.calls) == 0
    assert len(store.sessions) == 0

    # Nonexistent session on resume raises SessionNotFoundError.
    with pytest.raises(SessionNotFoundError):
        await orch.resume(uuid4())

    # Providing rubric_criteria allows execution to proceed.
    def responder(req: ModelRequest, attempt: int) -> str:
        if req.role == Role.PLANNER:
            return '{"difficulty": "easy", "branch_width": 1}'
        if req.role == Role.CRITIC:
            return json.dumps(
                {
                    "selected_node_id": None,
                    "accepted": False,
                    "rationale": "needs work",
                    "scores": {},
                }
            )
        return "draft output"

    cfg = preset_config("flash_effort_split")
    cfg = cfg.model_copy(update={"session": cfg.session.model_copy(update={"max_iterations": 1})})
    orch_rubric = _make_orchestrator(
        store,
        adapter,
        MockModelClient(responder=responder),
        cfg=cfg,
    )
    task_with_rubric = TaskSpec(
        task_id="open-ended-2",
        domain="open_ended",
        prompt="Write a design memo",
        rubric_criteria=(
            RubricCriterion(criterion_id="r1", description="Covers failure modes"),
        ),
    )
    res = await orch_rubric.run(task_with_rubric)
    assert res.solved is False
    assert len(store.sessions) == 1


async def test_orchestrator_pause_budget_stagnation_oracle_split_and_cleanup(
    tmp_path: Path,
) -> None:
    # 1. Cross-process pause_requested before iteration -> PAUSED_USER.
    store = _InMemorySearchStore()
    adapter = _FakeDomainAdapter()

    def sync_pause_responder(req: ModelRequest, attempt: int) -> str:
        if req.role == Role.PLANNER:
            # Flip pause_requested on all sessions right after Planner triage.
            for s in store.sessions.values():
                s.pause_requested = True
            return "unparseable planner text -> fallback MEDIUM"
        return "GOOD_PATCH"

    sink = JsonlEventSink(tmp_path / "events.jsonl")
    orch = _make_orchestrator(
        store,
        adapter,
        MockModelClient(responder=sync_pause_responder),
        sink=sink,
    )
    task = TaskSpec(task_id="t-pause", domain="code_git", prompt="Fix bug")
    res_paused = await orch.run(task)
    assert res_paused.solved is False
    assert res_paused.stop_reason == "paused_user"
    sess = await store.get_session(res_paused.session_id)
    assert sess is not None
    assert sess.status == SessionStatus.PAUSED_USER
    assert sess.spent_tokens > 0  # Planner ran cleanly despite unparseable output
    events = await store.list_events(res_paused.session_id)
    assert any(e.event_type == "session.paused_user" for e in events)
    assert (tmp_path / "events.jsonl").exists()

    # 2. Stagnation circuit breaker trips after K=2 non-improving iterations,
    #    never calling ESCALATION_WORKER until resume(..., escalate=True).
    store2 = _InMemorySearchStore()
    escalation_called = False
    allow_fix = False

    def stag_responder(req: ModelRequest, attempt: int) -> str:
        nonlocal escalation_called
        if req.role == Role.ESCALATION_WORKER:
            escalation_called = True
            return "GOOD_PATCH" if allow_fix else "BAD_PATCH"
        if req.role == Role.PLANNER:
            return '{"difficulty": "easy", "branch_width": 1}'
        if req.role == Role.CRITIC:
            # Pick first UUID in prompt if GOOD_PATCH is evaluated.
            for nid in store2.nodes:
                if str(nid) in req.prompt:
                    return json.dumps(
                        {
                            "selected_node_id": str(nid),
                            "accepted": allow_fix,
                            "rationale": "critic decision",
                            "scores": {str(nid): 1.0 if allow_fix else 0.4},
                        }
                    )
            return "{}"
        return "BAD_PATCH"

    cfg_stag = preset_config("flash_effort_split")
    cfg_stag = cfg_stag.model_copy(
        update={
            "session": cfg_stag.session.model_copy(
                update={"stagnation_window_k": 2, "max_iterations": 20}
            )
        }
    )
    orch2 = _make_orchestrator(
        store2,
        adapter,
        MockModelClient(responder=stag_responder),
        cfg=cfg_stag,
    )
    res_stag = await orch2.run(TaskSpec(task_id="t-stag", domain="code_git", prompt="Fix bug"))
    assert res_stag.solved is False
    assert res_stag.stop_reason == "paused_stagnation"
    assert escalation_called is False  # Zero silent escalation!
    stag_sess = await store2.get_session(res_stag.session_id)
    assert stag_sess is not None
    assert stag_sess.status == SessionStatus.PAUSED_STAGNATION
    stag_events = await store2.list_events(res_stag.session_id)
    assert any(e.event_type == "session.paused_stagnation" for e in stag_events)

    # Resume with widen=True and escalate=True -> invokes ESCALATION_WORKER & solves.
    allow_fix = True
    res_resumed = await orch2.resume(
        res_stag.session_id,
        add_usd=2.0,
        add_iterations=5,
        widen=True,
        escalate=True,
    )
    assert escalation_called is True
    assert res_resumed.solved is True
    assert res_resumed.oracle_solved is True
    assert res_resumed.stop_reason == "solved"

    # 3. Oracle vs Selected split: Tier 0 passes (oracle_solved=True),
    #    but Critic rejects (accepted=False) -> solved=False when budget/iters exhaust.
    store3 = _InMemorySearchStore()

    def reject_responder(req: ModelRequest, attempt: int) -> str:
        if req.role == Role.PLANNER:
            return '{"difficulty": "easy", "branch_width": 1}'
        if req.role == Role.CRITIC:
            return json.dumps(
                {
                    "selected_node_id": None,
                    "accepted": False,
                    "rationale": "Hardcoded shortcut rejected",
                    "scores": {},
                }
            )
        return "GOOD_PATCH"

    cfg_1iter = cfg_stag.model_copy(
        update={
            "session": cfg_stag.session.model_copy(
                update={"max_iterations": 1, "stagnation_window_k": 5}
            )
        }
    )
    orch3 = _make_orchestrator(
        store3,
        adapter,
        MockModelClient(responder=reject_responder),
        cfg=cfg_1iter,
    )
    res_split = await orch3.run(TaskSpec(task_id="t-split", domain="code_git", prompt="Fix bug"))
    assert res_split.oracle_solved is True
    assert res_split.solved is False
    split_sess = await store3.get_session(res_split.session_id)
    assert split_sess is not None
    assert split_sess.status == SessionStatus.PAUSED_BUDGET

    # 4. Adapter exception during apply_candidate still releases env via try/finally.
    store4 = _InMemorySearchStore()
    crashing_adapter = _FakeDomainAdapter(raise_on_apply=True)
    orch4 = _make_orchestrator(
        store4,
        crashing_adapter,
        MockModelClient(
            responder=lambda req, att: '{"difficulty": "easy", "branch_width": 1}'
            if req.role == Role.PLANNER
            else "patch"
        ),
        cfg=cfg_1iter,
    )
    with pytest.raises(RuntimeError, match="Simulated apply failure"):
        await orch4.run(TaskSpec(task_id="t-crash", domain="code_git", prompt="Fix bug"))
    assert crashing_adapter.active_envs == set()
    assert crashing_adapter.released_count >= 1


# ---------------------------------------------------------------------------
# 3. Steering CLI
# ---------------------------------------------------------------------------


async def test_cli_subcommands_steering_and_error_exits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["status", str(uuid4()), "--json"])
    assert parsed.command == "status"

    store = _InMemorySearchStore()
    adapter = _FakeDomainAdapter()

    def good_responder(req: ModelRequest, attempt: int) -> str:
        if req.role == Role.PLANNER:
            return '{"difficulty": "easy", "branch_width": 1}'
        if req.role == Role.CRITIC:
            for nid in store.nodes:
                if str(nid) in req.prompt:
                    return json.dumps(
                        {
                            "selected_node_id": str(nid),
                            "accepted": True,
                            "rationale": "ok",
                            "scores": {str(nid): 1.0},
                        }
                    )
            return "{}"
        return "GOOD_PATCH"

    client = MockModelClient(responder=good_responder)

    def store_factory(cfg: SmartLLMConfig) -> Any:
        return store

    def orch_factory(cfg: SmartLLMConfig, s: Any, **kwargs: Any) -> Orchestrator:
        return _make_orchestrator(store, adapter, client, cfg=cfg)

    # init-db
    rc_init = await run_cli_async(
        ["init-db", "--preset", "flash_effort_split", "--embedding-dim", "16"],
        store_factory=store_factory,
    )
    assert rc_init == 0
    assert store.init_dims == [16]
    capsys.readouterr()

    # start with --json
    rc_start = await run_cli_async(
        [
            "start",
            "--preset",
            "flash_effort_split",
            "--repo",
            ".",
            "--prompt",
            "Fix calc",
            "--task-id",
            "cli-task-1",
            "--verify-cmd",
            "pytest -q",
            "--protect",
            "tests/*",
            "--max-budget",
            "1.5",
            "--max-minutes",
            "10",
            "--json",
        ],
        store_factory=store_factory,
        orchestrator_factory=orch_factory,
    )
    assert rc_start == 0
    start_out = json.loads(capsys.readouterr().out)
    sid_str = start_out["session_id"]
    sid = UUID(sid_str)
    assert start_out["solved"] is True

    # status (text and --json)
    rc_status = await run_cli_async(
        ["status", sid_str, "--json"],
        store_factory=store_factory,
    )
    assert rc_status == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["session_id"] == sid_str

    # pause
    rc_pause = await run_cli_async(["pause", sid_str], store_factory=store_factory)
    assert rc_pause == 0
    assert await store.is_pause_requested(sid) is True

    # hint
    nodes = await store.list_session_nodes(sid)
    target_node = nodes[0]
    rc_hint = await run_cli_async(
        ["hint", sid_str, "Try binary search", "--node-id", str(target_node.node_id)],
        store_factory=store_factory,
    )
    assert rc_hint == 0
    hints = await store.list_hints(sid)
    assert any(h.guidance == "Try binary search" for h in hints)

    # prune
    rc_prune = await run_cli_async(
        ["prune", sid_str, str(target_node.node_id)],
        store_factory=store_factory,
    )
    assert rc_prune == 0
    pruned_node = await store.get_node(target_node.node_id)
    assert pruned_node is not None and pruned_node.status == NodeStatus.PRUNED
    capsys.readouterr()

    # resume
    rc_resume = await run_cli_async(
        [
            "resume",
            sid_str,
            "--add-budget",
            "1.0",
            "--add-minutes",
            "5",
            "--add-tokens",
            "1000",
            "--add-iterations",
            "3",
            "--widen",
            "--escalate",
            "--json",
        ],
        store_factory=store_factory,
        orchestrator_factory=orch_factory,
    )
    assert rc_resume == 0
    resume_out = json.loads(capsys.readouterr().out)
    assert resume_out["session_id"] == sid_str

    # Missing UUID errors return non-zero exit code without raising traceback.
    missing_sid = str(uuid4())
    for argv in (
        ["status", missing_sid],
        ["pause", missing_sid],
        ["prune", missing_sid, str(uuid4())],
        ["hint", missing_sid, "some hint"],
        ["resume", missing_sid],
    ):
        rc_err = await run_cli_async(
            argv,
            store_factory=store_factory,
            orchestrator_factory=orch_factory,
        )
        assert rc_err in (1, 2)
        capsys.readouterr()

    # main() entrypoint works with --help exit 0 or missing subcommand non-zero.
    with pytest.raises(SystemExit) as sys_exit:
        main(["--help"])
    assert sys_exit.value.code == 0


# ---------------------------------------------------------------------------
# 4. Dual-Regime BenchmarkHarness
# ---------------------------------------------------------------------------


async def test_benchmark_harness_baselines_and_dual_regimes() -> None:
    tasks = [
        TaskSpec(task_id="bench-1", domain="code_git", prompt="Fix 1"),
        TaskSpec(task_id="bench-2", domain="code_git", prompt="Fix 2"),
        TaskSpec(task_id="bench-3", domain="code_git", prompt="Fix 3"),
    ]

    def fake_runner(task: TaskSpec, baseline: BaselineKind) -> RunResult:
        # Task 1: both oracle & selected solved.
        # Task 2: oracle solved, selected failed (diagnostic split!).
        # Task 3: paused_stagnation (circuit breaker trip).
        if task.task_id == "bench-1":
            return RunResult(
                session_id=uuid4(),
                task_id=task.task_id,
                solved=True,
                oracle_solved=True,
                stop_reason="solved",
                best_node=None,
                total_nodes=4,
                total_tokens=1000,
                thought_tokens=200,
                total_usd=0.04,
                active_compute_seconds=3.0,
            )
        if task.task_id == "bench-2":
            return RunResult(
                session_id=uuid4(),
                task_id=task.task_id,
                solved=False,
                oracle_solved=True,
                stop_reason="max_iterations_reached",
                best_node=None,
                total_nodes=6,
                total_tokens=2000,
                thought_tokens=400,
                total_usd=0.08,
                active_compute_seconds=6.0,
            )
        return RunResult(
            session_id=uuid4(),
            task_id=task.task_id,
            solved=False,
            oracle_solved=False,
            stop_reason="paused_stagnation",
            best_node=None,
            total_nodes=3,
            total_tokens=3000,
            thought_tokens=600,
            total_usd=0.0,
            active_compute_seconds=9.0,
        )

    harness = BenchmarkHarness(task_runner=fake_runner)
    for kind in BaselineKind:
        summary = await harness.evaluate_suite(
            tasks, kind, mode=EconomicMode.METERED_API
        )
        assert isinstance(summary, BenchmarkSummary)
        assert summary.baseline == kind
        assert summary.mode == EconomicMode.METERED_API
        assert summary.total_tasks == 3
        assert summary.oracle_pass_at_tree == pytest.approx(2 / 3)
        assert summary.selected_pass_at_1 == pytest.approx(1 / 3)
        assert summary.mean_total_tokens == pytest.approx(2000.0)
        assert summary.mean_thought_tokens == pytest.approx(400.0)
        assert summary.mean_usd == pytest.approx(0.04)
        assert summary.mean_active_compute_seconds == pytest.approx(6.0)
        assert summary.circuit_breaker_trips == 1
        assert len(summary.results) == 3

    # Empty suite returns zeroed summary safely.
    empty_sum = await harness.evaluate_suite(
        [], BaselineKind.SMARTLLM_HYBRID, mode=EconomicMode.OVERNIGHT_LOCAL
    )
    assert empty_sum.total_tasks == 0
    assert empty_sum.oracle_pass_at_tree == pytest.approx(0.0)
    assert empty_sum.selected_pass_at_1 == pytest.approx(0.0)
    assert math.isfinite(empty_sum.mean_usd)

    # Orchestrator-backed harness run in OVERNIGHT_LOCAL mode across baselines.
    store = _InMemorySearchStore()
    adapter = _FakeDomainAdapter()

    def orch_responder(req: ModelRequest, attempt: int) -> str:
        if req.role == Role.PLANNER:
            return '{"difficulty": "easy", "branch_width": 1}'
        if req.role == Role.CRITIC:
            for nid in store.nodes:
                if str(nid) in req.prompt:
                    return json.dumps(
                        {
                            "selected_node_id": str(nid),
                            "accepted": True,
                            "rationale": "ok",
                            "scores": {str(nid): 1.0},
                        }
                    )
            return "{}"
        return "GOOD_PATCH"

    local_cfg = preset_config("overnight_local")
    local_cfg = local_cfg.model_copy(
        update={"session": local_cfg.session.model_copy(update={"max_iterations": 2})}
    )
    client = MockModelClient(responder=orch_responder)
    router = EffortRouter(
        local_cfg,
        clients={slot: client for slot in RoleSlot},
    )
    orch_harness = BenchmarkHarness(
        config=local_cfg,
        store=store,
        failure_ledger=store,
        adapter=adapter,
        router=router,
        embeddings=MockEmbeddingClient(dim=16),
    )
    local_summary = await orch_harness.evaluate_suite(
        [tasks[0]],
        BaselineKind.SMARTLLM_HYBRID,
        mode=EconomicMode.OVERNIGHT_LOCAL,
    )
    assert local_summary.mode == EconomicMode.OVERNIGHT_LOCAL
    assert local_summary.total_tasks == 1
    assert local_summary.selected_pass_at_1 == pytest.approx(1.0)
    assert local_summary.oracle_pass_at_tree == pytest.approx(1.0)
