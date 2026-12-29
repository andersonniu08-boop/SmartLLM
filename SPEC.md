# SPEC: SmartLLM Stage 1 — Part 2 (Slices 4–5: AB-MCTS, Tiered Verifiers, Orchestrator, Steering CLI, Telemetry & Eval Harness)

> **Audience**: Shared contract for `@architect`, `@implementer`, blind `@tester`, and read-only `@reviewer`.
> Blind `@tester` will author edge-case and post-merge integration tests strictly from this document and the files listed in `public_interfaces`.

---

## 1. Goal & Scope

- **Problem**: Part 1 (Slices 1–3, already implemented and verified on `main`) built Postgres + `pgvector` storage, unified role config / providers / dual-mode router / budget & circuit breaker, and `CodeGitAdapter`. Part 2 completes Stage 1 by implementing the search policy, tiered verifiers, resumable anytime orchestrator, human-readable live telemetry, full steering CLI, and dual-regime benchmark harness.
- **Goals (Part 2 — Slices 4–5)**:
  - **Slice 4 (`slice-4-abmcts-verifiers`)**:
    - Complete `ABMCTSSelector` (`smartllm/core/ab_mcts.py`) with separated `GEN` vs `CONT` backpropagation and stagnation pruning selection.
    - Complete `Tier0Ranker` (`smartllm/verifiers/tier0.py`), `ProbeVerifier` (`smartllm/verifiers/tier1_probe.py`), and `GenRMArbiter` (`smartllm/verifiers/tier2_genrm.py`).
  - **Slice 5a (`slice-5a-telemetry`)**:
    - Implement `TelemetrySnapshot`, `build_telemetry_snapshot`, and `render_telemetry` in `smartllm/interface/telemetry.py` matching `DESIGN.md` Section 4.
  - **Slice 5 (`slice-5-orchestrator-cli-eval`)**:
    - Complete resumable `Orchestrator` (`smartllm/core/orchestrator.py`) with Upfront Rubric Gate, Planner triage, AB-MCTS select/expand/verify/checkpoint loop, Failure Ledger retrieval & upsert, cross-process `pause_requested` checks, Diminishing-Returns Circuit Breaker auto-pause, and `resume(...)` with `--add-budget` / `--add-minutes` / `--widen` / `--escalate`.
    - Complete headless steering CLI (`smartllm/interface/cli.py`: `init-db`, `start`, `status`, `pause`, `prune`, `hint`, `resume`).
    - Complete dual-regime `BenchmarkHarness` (`smartllm/eval/harness.py`) supporting all 5 `BaselineKind`s and diagnostic split (`Oracle Pass@Tree` vs `Selected Pass@1`, circuit-breaker trips, USD-matched API & wall-clock-matched local modes).
- **Non-Goals**:
  - Do **not** modify Part 1 files (`migrations/`, `smartllm/memory/postgres.py`, `smartllm/config.py`, `smartllm/providers/*`, `smartllm/core/router.py`, `smartllm/core/budget.py`, `smartllm/adapters/code_git.py`).
  - Do **not** build Stage 2 MCP server or web UI.

### Non-Negotiable Architectural Invariants
1. **Strict Domain Isolation**: `smartllm/core/` and `smartllm/verifiers/` MUST NOT import `subprocess`, `git`, `docker`, or `pytest`. All git/sandbox execution goes strictly through `DomainAdapter`.
2. **Tier 1 Probes Are Arbiter Evidence, Never Hard Filters**: `ProbeVerifier.gather_evidence` returns `list[ProbeEvidence]` passed to `GenRMArbiter.audit_passing_candidates`; a failing synthesized probe NEVER auto-rejects a Tier 0 passing candidate on its own.
3. **Separated `GEN` vs `CONT` Attribution**: `backpropagate_path` updates `GEN` posterior on the expansion parent when `action == TreeAction.GEN`, and updates `CONT` posteriors on concrete refined children/ancestors without conflating sibling-generation variance with refinement depth.
4. **Crash-Safe Checkpointing**: Every search iteration in `Orchestrator` commits via `store.checkpoint_step(StepCheckpoint(...))` and ALWAYS releases isolated environments in `try/finally: await adapter.release_env(env)`.
5. **Upfront Rubric Gate**: When `not adapter.has_deterministic_tier0` and `not task.rubric_criteria`, `Orchestrator.run(task)` MUST raise `RubricRequiredError` before invoking any model or spending compute.
6. **Zero Silent Escalation**: `Orchestrator` only invokes `Role.ESCALATION_WORKER` when explicitly enabled (e.g., `resume(..., escalate=True)`), respecting `EffortRouter`'s escalation guard.

---

## 2. Public Interfaces & Contracts

### Frozen `public_interfaces` (Read-Only to `@implementer`)
1. `smartllm/types.py`
2. `smartllm/memory/models.py`
3. `smartllm/memory/store.py`
4. `smartllm/providers/base.py`
5. `smartllm/adapters/base.py`
6. `smartllm/interface/events.py`

---

### Slice 4 Contract (`slice-4-abmcts-verifiers`)

#### `smartllm/core/ab_mcts.py`
- `ABMCTSSelector`:
  - `should_prune(node) -> bool`: True iff `node.status is NodeStatus.OPEN and node.stagnation_count >= threshold`.
  - `prune_candidates(nodes) -> list[UUID]`: returns `node_id`s matching `should_prune`.
  - `select(root_id, nodes, posteriors, children_by_parent) -> SelectionDecision`:
    - Raises `KeyError` if `root_id not in nodes`.
    - Traverses from `root_id` skipping non-`OPEN` children (`PRUNED`, `DEAD_END`, `VERIFIED`).
    - Samples `gen_draw ~ Beta(gen_alpha, gen_beta)` vs each open child's `cont_draw ~ Beta(cont_alpha, cont_beta)`.
    - Returns `SelectionDecision(action=TreeAction.GEN, target_node_id=current_id, ...)` when no open children exist or `gen_draw >= best_child_draw`; otherwise descends and returns `CONT` at an open leaf child.
  - `backpropagate_path(path, action, reward, posteriors) -> list[tuple[UUID, str]]`:
    - Validates `math.isfinite(reward)` (raises `ValueError` if NaN/inf); clamps `reward` to `[0.0, 1.0]`.
    - If `path` is empty, returns `[]`.
    - Creates missing `NodePosterior(node_id=nid)` entries in `posteriors` if absent.
    - When `action == TreeAction.GEN`: updates `gen` posterior (`update_gen(reward)`) on `path[-1]` (the node where siblings were spawned), and updates `cont` posterior (`update_cont(reward)`) on every ancestor `path[:-1]` (since descending through those ancestors led to this reward).
    - When `action == TreeAction.CONT`: updates `cont` posterior (`update_cont(reward)`) on `path[-1]` and every ancestor `path[:-1]`.
    - Returns ordered list of `(node_id, "gen" | "cont")` updates performed.

#### `smartllm/verifiers/tier0.py`
- `Tier0Ranker`:
  - `partition_passing(candidates)`: splits into `(passing, failing)` where passing requires `signal.passed_all and not signal.protected_path_violation`, both sorted descending by `signal.rank_key()`.
  - `top_k_for_critic(failing, *, k=3)`: filters out `protected_path_violation`, sorts descending by `signal.rank_key()`, returns top `k` (returns `[]` if `k <= 0`).
  - `deduplicate_by_error_signature(failing)`: keeps the highest-ranked candidate per distinct non-empty `error_signature` (preserving candidates with empty `error_signature`) sorted descending by `rank_key()`.

#### `smartllm/verifiers/tier1_probe.py`
- `ProbeVerifier(router: EffortRouter, adapter: DomainAdapter)`:
  - `last_usage: list[UsageRecord]` records all `UsageRecord`s from the most recent `synthesize_probes` / `gather_evidence` call.
  - `synthesize_probes(task_prompt, candidates, *, max_probes=3, shared_prefix="") -> list[ProbeInput]`:
    - If `max_probes <= 0` or `len(candidates) < 2`: returns `[]` without calling the model.
    - Prompts `Role.PROBE_SYNTHESIZER` via `router.invoke(...)` passing candidate hypotheses/summaries and requesting a JSON array of probes (`probe_id`, `description`, `payload`, optional `command`, optional `expected_behavior`).
    - Parses raw JSON or fenced ` ```json ... ``` ` blocks resiliently; falls back to `[]` if malformed (never crashes on noisy model text). Truncates to `max_probes`.
  - `gather_evidence(task_prompt, candidates, *, max_probes=3, shared_prefix="") -> list[ProbeEvidence]`:
    - Calls `synthesize_probes(...)`; if no probes returned, returns `[]`.
    - For each candidate, calls `env = await adapter.isolate_env(candidate.state_ref)` inside `try/finally: await adapter.release_env(env)` and runs each probe via `adapter.run_probe(env, candidate.state_ref, probe)`.
    - For each probe, constructs `ProbeEvidence(probe=probe, results=tuple(results), outputs_diverge=...)` where `outputs_diverge` is `True` iff at least two candidates differ in `(exit_code, stdout.strip(), stderr.strip(), timed_out)`.
    - NEVER filters out candidates; returns all collected `ProbeEvidence`.

#### `smartllm/verifiers/tier2_genrm.py`
- `GenRMArbiter(router: EffortRouter, *, group_size: int = 4)`:
  - `audit_passing_candidates(task_prompt, candidates, probe_evidence=None, *, rubric_criteria=(), shared_prefix="") -> ArbiterDecision`:
    - If `candidates` is empty: returns `ArbiterDecision(selected_node_id=None, accepted=False, rationale="No candidates provided.", reward_scores={})`.
    - Runs grouped tournament elimination in rounds of size `self._group_size` (using `Role.CRITIC` via `router.invoke(...)`) until 1 finalist remains, passing rendered diffs, `GroundingSignal` summaries, `probe_evidence` (if any), and `rubric_criteria` (if any), explicitly instructing the Critic to reject reward-hacking/hardcoded shortcuts (`accepted: false`).
    - Parses structured JSON response (`selected_node_id`, `accepted`, `rationale`, `scores: {node_id_str: float}`, optional `lessons`) with resilient fallback: if JSON is unparseable, falls back deterministically to the first (highest Tier 0 ranked) candidate with `accepted=True` and score `1.0`.
    - Clamps all `reward_scores` to `[0.0, 1.0]` (ignoring non-finite values) and collects all `UsageRecord`s in `decision.usage_records`.
  - `score_partial_failures(task_prompt, candidates, *, rubric_criteria=(), shared_prefix="") -> ArbiterDecision`:
    - If `candidates` is empty: returns `ArbiterDecision(selected_node_id=None, accepted=False, rationale="No failing candidates.", reward_scores={})`.
    - Prompts `Role.CRITIC` to rank partial failures, emit graded `reward_scores` in `[0.0, 1.0]`, and distill plain-English `FailureLesson` objects (normalized `hypothesis`, `error_signature`, `root_cause_lesson`, `node_ids`, `session_id`, `domain`) with `accepted=False`.
    - If Critic JSON omits a candidate's score, defaults that candidate's score to `signal.deterministic_score` clamped to `[0.0, 1.0]`.

---

### Slice 5a Contract (`slice-5a-telemetry`)

#### `smartllm/interface/telemetry.py`
- `build_telemetry_snapshot(session, nodes, lessons=(), *, budget=None, breaker=None, recent_score_delta=0.0, max_lessons=3) -> TelemetrySnapshot`:
  - Counts `explored_nodes = len(nodes)`, `pruned_nodes`, `dead_end_nodes`, `verified_nodes`.
  - Finds best node by `grounding.rank_key()` (excluding `protected_path_violation=True`) and extracts `best_node_id`, `best_stage`, `best_tier0_score`, `best_passed_checks`, `best_total_checks`.
  - Formats top `max_lessons` lessons ordered by descending `occurrence_count` as plain-English bullets `"[x{occurrence_count}] {root_cause_lesson}"`.
  - Sets `stagnation_warning`:
    - When `session.status == SessionStatus.PAUSED_STAGNATION` or `(breaker and breaker.tripped)`: explicit paused warning + populates `pause_options` with the 3 required actions: `("(a) Stop and return best candidate", "(b) Add budget and widen search", "(c) Escalate to escalate_model")`.
    - When `breaker` has `stagnant_iterations > 0` and not tripped: `"Stagnation {stagnant_iterations}/{window_k} — {remaining} more non-improving iteration(s) triggers circuit-breaker pause."`.
- `render_telemetry(snapshot: TelemetrySnapshot) -> str`:
  - Concise multi-line human-readable block showing: Session ID, Mode, Status, Iteration, Budget (`$spent / $max`, tokens + thought tokens, active time / max minutes), Tree counts (explored/pruned/dead-end/verified), Best Tier 0 node/stage/score + recent delta, Top Lessons, and Warning/Pause Options when present.

---

### Slice 5 Contract (`slice-5-orchestrator-cli-eval`)

#### `smartllm/core/orchestrator.py`
- `RubricRequiredError(ValueError)`
- `Orchestrator`:
  - `async def run(self, task: TaskSpec) -> RunResult`:
    1. **Upfront Rubric Gate**: if `not self._adapter.has_deterministic_tier0` and `not task.rubric_criteria`: raise `RubricRequiredError(...)` immediately before creating a session or calling any model.
    2. Creates a persistent session via `store.create_session(task, caps, mode=config.session.mode, rubric_criteria=task.rubric_criteria)`.
    3. Snapshots initial state via `adapter.snapshot_initial_state(task_with_session_id)` and persists root `SearchNode` via `store.add_node(...)`.
    4. Runs Planner triage (`Role.PLANNER`) to classify `DifficultyTier` (`easy` / `medium` / `hard`, defaulting to `MEDIUM` on parse fallback) and determine initial branch width.
    5. Runs the anytime loop (`_execute_loop`):
       - Before each iteration:
         - Check `await store.is_pause_requested(session_id)`: if True, update status to `SessionStatus.PAUSED_USER`, emit `session.paused_user`, return `RunResult(solved=False, stop_reason="paused_user", ...)`.
         - Check `budget.snapshot().exhausted`: if True, update status to `SessionStatus.PAUSED_BUDGET`, emit `session.paused_budget`, return `RunResult(solved=False, stop_reason=snap.stop_reason, ...)`.
       - Select via `selector.select(...)` (`GEN` vs `CONT`).
       - Assemble context: load active `hints = await store.list_hints(session_id)`, compute `shared_prefix = build_stable_prompt_prefix(task, hints)`, query top-`k` `FailureLessonMatch` from `failure_ledger` using `embeddings.embed(...)`.
       - Expand:
         - If `GEN`: call `router.build_gen_requests(...)` + `await router.fan_out(requests)` (or if `escalate=True`, invoke `Role.ESCALATION_WORKER` with `allow_escalation=True`).
         - If `CONT`: invoke `Role.EXPANDER` (or `Role.ESCALATION_WORKER` if `escalate=True`) with parent's `distilled_summary` and `GroundingSignal` error excerpt.
       - For each candidate response:
         - Isolate env (`await adapter.isolate_env(parent_node.state_ref)`), apply candidate (`apply_candidate`), verify deterministically (`verify_deterministic`), render diff (`render_for_critic`), and ALWAYS `await adapter.release_env(env)` in `try/finally`.
       - Partition with `Tier0Ranker.partition_passing(...)`:
         - If clean Tier 0 passers exist: set `oracle_solved = True`. If `len(passing) >= 2`, call `probe_verifier.gather_evidence(...)`. Call `arbiter.audit_passing_candidates(...)`. If `decision.accepted` and `decision.selected_node_id`: commit atomic `StepCheckpoint` marking winner `NodeStatus.VERIFIED`, update session status to `SessionStatus.SOLVED`, emit `session.solved`, return `RunResult(solved=True, oracle_solved=True, stop_reason="solved", ...)`.
       - Otherwise (no accepted winner):
         - Select `Tier0Ranker.top_k_for_critic(failing)`, call `arbiter.score_partial_failures(...)`, embed extracted `FailureLesson`s via `embeddings.embed(..., EmbeddingTask.DOCUMENT)`, update `ABMCTSSelector.backpropagate_path(...)`, prune any stagnated subtrees via `store.prune_subtree(...)`, commit atomic `StepCheckpoint`, record iteration & active compute time on `BudgetController`.
         - Observe `StagnationCircuitBreaker.observe(IterationSignal(...))`: if `state.tripped`: update session status to `SessionStatus.PAUSED_STAGNATION`, emit `session.paused_stagnation` with 3 explicit options, return `RunResult(solved=False, stop_reason="paused_stagnation", ...)`.
  - `async def resume(self, session_id, *, add_usd=0.0, add_minutes=0.0, add_tokens=0, add_iterations=0, widen=False, escalate=False) -> RunResult`:
    - Loads existing session via `store.get_session(session_id)` (raises `SessionNotFoundError` if missing).
    - Calls `store.extend_session_budget(...)` (clearing `pause_requested=False`), updates status back to `SessionStatus.RUNNING`, restores `BudgetController` from persisted `spent_*` totals and `nodes`/`posteriors` from `store.list_session_nodes(session_id)`, and continues `_execute_loop` (forcing an initial `GEN` step if `widen=True`, and enabling `Role.ESCALATION_WORKER` with `allow_escalation=True` if `escalate=True`).

#### `smartllm/interface/cli.py`
- Implements `build_parser()`, `run_cli_async(argv=None, *, store_factory=None, orchestrator_factory=None) -> int`, and `main(argv=None) -> int`:
  - `init-db`: calls `store.init_schema(embedding_dim=...)`.
  - `start`: loads config (`--config` or `--preset`), applies `--max-budget` / `--max-minutes`, builds `TaskSpec`, runs `Orchestrator.run(task)`, prints telemetry (or JSON with `--json`), returns `0` on success.
  - `status <session_id>`: loads session, nodes, recent events/lessons, renders `render_telemetry(...)` (or JSON with `--json`). Returns `1` if session not found.
  - `pause <session_id>`: calls `store.set_pause_requested(session_id, True)`.
  - `prune <session_id> <node_id>`: calls `store.prune_subtree(node_id)` and prints pruned count.
  - `hint <session_id> <guidance>`: calls `store.add_hint(session_id, guidance, node_id=...)`.
  - `resume <session_id>`: calls `Orchestrator.resume(session_id, add_usd=..., add_minutes=..., add_tokens=..., add_iterations=..., widen=..., escalate=...)` and prints telemetry (or JSON with `--json`).

#### `smartllm/eval/harness.py`
- `BenchmarkHarness.evaluate_suite(tasks, baseline, *, mode=None) -> BenchmarkSummary`:
  - Supports all 5 `BaselineKind`s (`SINGLE_WORKER`, `SINGLE_CRITIC`, `BEST_OF_N_WORKER`, `SEQUENTIAL_CRITIC`, `SMARTLLM_HYBRID`).
  - Uses injected `task_runner` if supplied (for fast deterministic harness tests) or configures and runs `Orchestrator` with baseline-appropriate caps/widths for each task under the requested `EconomicMode` (`METERED_API` dollar-matched vs `OVERNIGHT_LOCAL` wall-clock-matched).
  - Returns `BenchmarkSummary` with `oracle_pass_at_tree`, `selected_pass_at_1`, `mean_total_tokens`, `mean_thought_tokens`, `mean_usd`, `mean_active_compute_seconds`, `circuit_breaker_trips`, and `results`.

---

## 3. Error Semantics

| Condition | Expected Error / Return | Recovery / Side Effects |
| :--- | :--- | :--- |
| Open-ended domain (`has_deterministic_tier0=False`) without `rubric_criteria` | `RubricRequiredError` | Zero model calls, zero sessions created |
| `resume()` on nonexistent `session_id` | `SessionNotFoundError` | No state mutated |
| `pause_requested=True` detected before iteration | Returns `RunResult(solved=False, stop_reason="paused_user")` | Session status set to `PAUSED_USER` |
| Budget cap exhausted | Returns `RunResult(solved=False, stop_reason=<cap_reason>)` | Session status set to `PAUSED_BUDGET` |
| `StagnationCircuitBreaker` trips | Returns `RunResult(solved=False, stop_reason="paused_stagnation")` | Session status set to `PAUSED_STAGNATION`, event includes 3 choices |
| Malformed JSON from `ProbeVerifier` or `GenRMArbiter` | Graceful deterministic fallback | Never crashes orchestrator loop |
| `backpropagate_path` with `NaN`/`inf` reward | `ValueError` | Posteriors unchanged |
| `cli status`/`pause`/`prune`/`hint` with missing UUID | Non-zero exit code (`1` or `2`) + clear stderr message | No unhandled traceback |

---

## 4. Edge Cases & Boundary Conditions

- `ABMCTSSelector.backpropagate_path` with `TreeAction.GEN` updates `GEN` on `path[-1]` and `CONT` on `path[:-1]`; with `TreeAction.CONT` updates `CONT` on all nodes in `path`.
- `ProbeVerifier.gather_evidence` ALWAYS calls `adapter.release_env` even if `adapter.run_probe` raises an exception.
- `GenRMArbiter.audit_passing_candidates` with > `group_size` candidates runs multiple tournament rounds until 1 finalist remains, and can reject a shortcut candidate (`accepted=False`) even if Tier 0 passed (causing `oracle_solved=True` and `solved=False`!).
- `Orchestrator` cleanly handles `pause_requested=True` between iterations and resumes seamlessly with `resume(session_id, add_usd=..., widen=True, escalate=True)` preserving prior nodes, hints, and failure lessons.
- `render_telemetry` accurately displays `Stagnation X/K` warnings while running and all 3 explicit choices `(a)/(b)/(c)` when `PAUSED_STAGNATION`.
- Domain isolation AST check continues to pass across ALL files in `smartllm/memory/`, `smartllm/core/`, and `smartllm/verifiers/` (zero imports of `subprocess`, `git`, `docker`, or `pytest`).

---

## 5. Post-Merge Integration Scenarios

1. **Full End-to-End Orchestrator + Pause/Resume + Steering Flow** (Zero-Cost `MockModelClient`/`MockEmbeddingClient` + Live Postgres + Temp Git Repo):
   - Start a session on a buggy temp git repo, verify failed iteration checkpoints & failure lessons + telemetry output, trigger `pause_requested=True` (verify `PAUSED_USER`), inject a steering `hint` and `prune` a dead branch, call `resume(..., add_usd=1.0, widen=True)` with a fixing patch, verify Tier 0 pass → Tier 1 probe evidence → Tier 2 Arbiter acceptance → `SessionStatus.SOLVED` with `oracle_solved=True` & `solved=True` and 0 leftover worktrees.
2. **Stagnation Circuit Breaker Auto-Pause & Escalation Resume**:
   - Feed repeated non-improving candidates for `K=2` iterations, verify auto-pause (`PAUSED_STAGNATION`), verify telemetry shows all 3 choices `(a)/(b)/(c)`, then `resume(..., escalate=True)` and verify `Role.ESCALATION_WORKER` is invoked.
3. **Upfront Rubric Gate Enforcement**:
   - Run `Orchestrator.run` against a mock non-deterministic adapter (`has_deterministic_tier0=False`) with empty `rubric_criteria` → raises `RubricRequiredError` with 0 model calls; confirm succeeds once `rubric_criteria` are provided.
4. **CLI Steering Commands + Dual-Regime Benchmark Harness**:
   - Exercise `init-db`, `start`, `status`, `pause`, `prune`, `hint`, `resume` via `run_cli_async` with injected factories, and run `BenchmarkHarness.evaluate_suite` in both `METERED_API` and `OVERNIGHT_LOCAL` modes verifying `Oracle Pass@Tree` vs `Selected Pass@1` diagnostic split.

---

## 6. Acceptance Criteria

- [ ] All Part 1 tests (40 passed, 2 skipped) continue to pass without regression
- [ ] All Part 2 blind `@tester` tests (Slice 4, Slice 5a, Slice 5, and post-merge integration) pass against live PostgreSQL 17 + `pgvector` and temp git repos
- [ ] `compileall`, `mypy --strict`, `ruff`, and `pytest -v` all exit `0`
- [ ] Strictly read-only `@reviewer` (`pro`) approves all per-slice diffs and post-merge diff with 0 `BLOCKING` findings
