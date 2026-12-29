"""Core domain-agnostic data contracts for SmartLLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4


class EffortLevel(StrEnum):
    """Reasoning effort tiers mapped onto provider controls (e.g. Gemini thinking_level)."""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Role(StrEnum):
    """Specialized model roles routed by breadth vs. precision requirements."""

    PLANNER = "planner"
    EXPANDER = "expander"
    ESCALATION_WORKER = "escalation_worker"
    COMPRESSOR = "compressor"
    PROBE_SYNTHESIZER = "probe_synthesizer"
    CRITIC = "critic"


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
class TaskSpec:
    """Domain-agnostic description of a problem for SmartLLM to solve."""

    task_id: str
    domain: str
    prompt: str
    repo_path: str | None = None
    base_ref: str = "HEAD"
    verify_commands: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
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
    protected_path_violation: bool = False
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
    expected_behavior: str = ""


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
    """Execution evidence comparing two or more candidates on a distinguishing probe.

    Fed into the Tier 2 GenRM Arbiter rather than used as a hard automatic filter,
    preventing buggy LLM-generated assertions from rejecting valid candidates.
    """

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

    run_id: UUID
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
    diff_stat: str = ""
    grounding: GroundingSignal | None = None
    critic_score: float | None = None
    tokens_spent: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class FailureLesson:
    """Normalized dead-end entry stored in the pgvector Failure Ledger."""

    run_id: UUID
    domain: str
    hypothesis: str
    error_signature: str
    root_cause_lesson: str
    embedding_model: str
    embedding: tuple[float, ...] = ()
    lesson_id: UUID = field(default_factory=uuid4)
    node_id: UUID | None = None
    hit_count: int = 1


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """Fine-grained token and cost accounting (explicitly tracking hidden thought tokens)."""

    role: Role
    provider: str
    model: str
    effort_level: EffortLevel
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
class RunEvent:
    """Structured lifecycle event written to JSONL/DB for CLI telemetry & Stage 2 UI/MCP."""

    run_id: UUID
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    node_id: UUID | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final outcome of an anytime SmartLLM search run."""

    run_id: UUID
    task_id: str
    solved: bool
    stop_reason: str
    best_node: SearchNode | None
    total_nodes: int
    total_tokens: int
    thought_tokens: int
    total_usd: float
    wall_clock_seconds: float
    oracle_solved: bool = False
