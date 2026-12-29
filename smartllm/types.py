"""Core domain-agnostic data contracts for SmartLLM (v0.2).

Frozen public interface for Stage 1 — Part 1 (Slices 1-3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4


class EconomicMode(StrEnum):
    """Dual operating regimes governing concurrency, caching, and caps."""

    METERED_API = "metered_api"
    OVERNIGHT_LOCAL = "overnight_local"


class SessionStatus(StrEnum):
    """Lifecycle states of a persistent, resumable SmartLLM session."""

    RUNNING = "running"
    PAUSED_USER = "paused_user"
    PAUSED_STAGNATION = "paused_stagnation"
    PAUSED_BUDGET = "paused_budget"
    SOLVED = "solved"
    STOPPED = "stopped"
    FAILED = "failed"


class EffortLevel(StrEnum):
    """Reasoning effort tiers mapped onto provider controls."""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RoleSlot(StrEnum):
    """Five pluggable model role slots configured in smartllm.toml."""

    WORKER_MODEL = "worker_model"
    CRITIC_MODEL = "critic_model"
    PROBE_MODEL = "probe_model"
    COMPRESSOR_MODEL = "compressor_model"
    ESCALATE_MODEL = "escalate_model"


class Role(StrEnum):
    """Logical orchestrator roles mapped onto the five pluggable RoleSlots."""

    PLANNER = "planner"
    EXPANDER = "expander"
    ESCALATION_WORKER = "escalation_worker"
    COMPRESSOR = "compressor"
    PROBE_SYNTHESIZER = "probe_synthesizer"
    CRITIC = "critic"


ROLE_TO_SLOT: dict[Role, RoleSlot] = {
    Role.PLANNER: RoleSlot.CRITIC_MODEL,
    Role.EXPANDER: RoleSlot.WORKER_MODEL,
    Role.ESCALATION_WORKER: RoleSlot.ESCALATE_MODEL,
    Role.COMPRESSOR: RoleSlot.COMPRESSOR_MODEL,
    Role.PROBE_SYNTHESIZER: RoleSlot.PROBE_MODEL,
    Role.CRITIC: RoleSlot.CRITIC_MODEL,
}


class DifficultyTier(StrEnum):
    """Planner-estimated task difficulty governing initial search policy."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class NodeStatus(StrEnum):
    OPEN = "open"
    VERIFIED = "verified"
    PRUNED = "pruned"
    DEAD_END = "dead_end"


class ActionOrigin(StrEnum):
    ROOT = "root"
    GEN = "gen"
    CONT = "cont"
    ESCALATE = "escalate"


class VerificationStage(StrEnum):
    """Ordered deterministic verification milestones for graded Tier 0 scoring."""

    PATCH_FAILED = "patch_failed"
    SYNTAX_FAILED = "syntax_failed"
    BUILD_FAILED = "build_failed"
    TYPECHECK_FAILED = "typecheck_failed"
    TESTS_FAILED = "tests_failed"
    TESTS_PASSED = "tests_passed"


STAGE_ORDER: dict[VerificationStage, int] = {
    VerificationStage.PATCH_FAILED: 0,
    VerificationStage.SYNTAX_FAILED: 1,
    VerificationStage.BUILD_FAILED: 2,
    VerificationStage.TYPECHECK_FAILED: 3,
    VerificationStage.TESTS_FAILED: 4,
    VerificationStage.TESTS_PASSED: 5,
}


@dataclass(frozen=True, slots=True)
class RubricCriterion:
    """User-confirmed pass/fail criterion for open-ended / non-verifiable tasks."""

    criterion_id: str
    description: str
    required: bool = True
    verification_source: str = ""


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Domain-agnostic description of a problem for SmartLLM to solve."""

    task_id: str
    domain: str
    prompt: str
    repo_path: str | None = None
    base_ref: str = "HEAD"
    verify_commands: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    rubric_criteria: tuple[RubricCriterion, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StateRef:
    """Immutable pointer to an externalized state snapshot (e.g. git commit SHA)."""

    ref_id: str
    domain: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EnvHandle:
    """Handle to an isolated execution sandbox (e.g. git worktree path)."""

    env_id: str
    workdir: str
    state_ref: StateRef
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Structured candidate output produced by an expander or refinement worker."""

    raw_text: str
    hypothesis: str = ""
    patch_text: str = ""
    strategy_tag: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiffStat:
    """Structured summary of lines and files touched by a candidate transition."""

    files_changed: int = 0
    insertions: int = 0
    deletions: int = 0
    changed_paths: tuple[str, ...] = ()

    @property
    def diff_lines(self) -> int:
        return self.insertions + self.deletions


@dataclass(frozen=True, slots=True)
class GroundingSignal:
    """Graded Tier 0 deterministic verification result."""

    passed_all: bool
    stage_reached: VerificationStage
    deterministic_score: float
    passed_checks: int = 0
    total_checks: int = 0
    error_signature: str = ""
    error_excerpt: str = ""
    diff_lines: int = 0
    diff_stat: DiffStat | None = None
    protected_path_violation: bool = False
    timed_out: bool = False
    command_outputs: dict[str, str] = field(default_factory=dict)

    def rank_key(self) -> tuple[bool, int, float, int, int]:
        """Deterministic ordering key (higher is better; smaller diff breaks ties)."""
        return (
            not self.protected_path_violation,
            STAGE_ORDER[self.stage_reached],
            self.deterministic_score,
            self.passed_checks,
            -self.diff_lines,
        )


@dataclass(frozen=True, slots=True)
class ProbeInput:
    """Distinguishing probe synthesized to separate surviving Tier 0 candidates."""

    probe_id: str
    description: str
    payload: str
    command: str = ""
    expected_behavior: str = ""
    timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Observed execution output of a single candidate on a Tier 1 probe."""

    probe_id: str
    candidate_node_id: UUID
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass(frozen=True, slots=True)
class ProbeEvidence:
    """Execution evidence comparing surviving candidates on a distinguishing probe."""

    probe: ProbeInput
    results: tuple[ProbeResult, ...]
    outputs_diverge: bool


@dataclass(slots=True)
class NodePosterior:
    """Separated Beta posteriors for AB-MCTS GEN (breadth) vs. CONT (depth)."""

    node_id: UUID
    gen_alpha: float = 1.0
    gen_beta: float = 1.0
    gen_pulls: int = 0
    cont_alpha: float = 1.0
    cont_beta: float = 1.0
    cont_pulls: int = 0

    @property
    def gen_mean(self) -> float:
        return self.gen_alpha / (self.gen_alpha + self.gen_beta)

    @property
    def cont_mean(self) -> float:
        return self.cont_alpha / (self.cont_alpha + self.cont_beta)

    def update_gen(self, reward: float) -> None:
        clamped = min(max(reward, 0.0), 1.0)
        self.gen_alpha += clamped
        self.gen_beta += 1.0 - clamped
        self.gen_pulls += 1

    def update_cont(self, reward: float) -> None:
        clamped = min(max(reward, 0.0), 1.0)
        self.cont_alpha += clamped
        self.cont_beta += 1.0 - clamped
        self.cont_pulls += 1


@dataclass(slots=True)
class SearchNode:
    """Persistent node in the externalized search tree."""

    session_id: UUID
    state_ref: StateRef
    node_id: UUID = field(default_factory=uuid4)
    parent_id: UUID | None = None
    depth: int = 0
    hypothesis: str = ""
    strategy_tag: str = "root"
    action_origin: ActionOrigin = ActionOrigin.ROOT
    status: NodeStatus = NodeStatus.OPEN
    visit_count: int = 0
    stagnation_count: int = 0
    distilled_summary: str = ""
    diff_stat: DiffStat = field(default_factory=DiffStat)
    grounding: GroundingSignal | None = None
    critic_score: float | None = None
    tokens_spent: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class SessionRecord:
    """First-class persistent, resumable SmartLLM search session."""

    task_spec: TaskSpec
    mode: EconomicMode = EconomicMode.METERED_API
    session_id: UUID = field(default_factory=uuid4)
    status: SessionStatus = SessionStatus.RUNNING
    rubric_criteria: tuple[RubricCriterion, ...] = ()
    difficulty_tier: DifficultyTier | None = None
    max_usd_budget: float = 2.0
    max_total_tokens: int = 500_000
    max_wall_clock_minutes: float = 60.0
    max_iterations: int = 40
    stagnation_window_k: int = 3
    pause_requested: bool = False
    best_node_id: UUID | None = None
    stop_reason: str | None = None
    spent_tokens: int = 0
    spent_thought_tokens: int = 0
    spent_usd: float = 0.0
    active_compute_seconds: float = 0.0
    iterations_completed: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class SessionHint:
    """Timestamped human steering guidance injected into subsequent prompts."""

    session_id: UUID
    guidance: str
    hint_id: UUID = field(default_factory=uuid4)
    node_id: UUID | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class FailureLesson:
    """Normalized dead-end entry stored in the pgvector Failure Ledger."""

    session_id: UUID
    domain: str
    hypothesis: str
    error_signature: str
    root_cause_lesson: str
    embedding_model: str
    embedding: tuple[float, ...] = ()
    lesson_id: UUID = field(default_factory=uuid4)
    occurrence_count: int = 1
    node_ids: tuple[UUID, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """Fine-grained token and cost accounting (explicitly tracking hidden thought tokens)."""

    role_slot: RoleSlot
    role: Role
    provider: str
    model: str
    effort_level: EffortLevel | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cached_tokens: int = 0
    usd_cost: float = 0.0
    latency_ms: int = 0
    node_id: UUID | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thought_tokens


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """Structured lifecycle event written to Postgres/JSONL for telemetry and Stage 2 UI."""

    session_id: UUID
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    node_id: UUID | None = None
    seq_id: int | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final outcome of an anytime SmartLLM session."""

    session_id: UUID
    task_id: str
    solved: bool
    stop_reason: str
    best_node: SearchNode | None
    total_nodes: int
    total_tokens: int
    thought_tokens: int
    total_usd: float
    active_compute_seconds: float
    oracle_solved: bool = False
