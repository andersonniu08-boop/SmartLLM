# SmartLLM — System Design Doc (v0.2)

**Status:** Stage 1 Decisions Locked · Product Framing Updated  
**Goal:** Give everyday users the **unbounded, resumable test-time compute** experience that public AI interfaces currently cap behind fixed effort sliders, single-turn timeouts, and ephemeral chat windows. SmartLLM is **not** trying to replicate frontier lab weights using only a Flash-class model; instead, it is a controllable, persistent anytime-compute harness that wraps *any* model a user can afford—cloud API or local—and treats inference as an explicit **search, verification, and memory** problem governed by an outer orchestrator.

**Core Constraints:**

1. **Capability-Ceiling Realism:** Test-time compute is not a 1-to-1 substitute for pretraining scale. Empirical scaling studies show that inference-time search lets a weaker or cheaper model outperform a much larger single-pass model *only* when the base model already has a non-trivial pass rate on the task. When a problem sits outside the active model's capability ceiling, infinite search burns budget without converging. SmartLLM must therefore optimize **accuracy per dollar (API mode)** or **accuracy per wall-clock minute (local mode)** and detect stagnation early.
2. **Expectation Transparency:** Never disguise wheel-spinning as "deep reasoning." Every session continuously surfaces marginal progress, plain-English failure lessons, and diminishing-returns signals—and automatically pauses with clear user options the moment additional compute stops paying off.

---

## 0. Stage 1 Locked Decisions

| Decision Area | Stage 1 Choice | Rationale & Stage 2 Path |
| --- | --- | --- |
| **Target Domain** | `code_git` (isolated `git worktree` sandboxes + read-only eval test boundary) | Deterministic Tier 0 grounding (build, lint, typecheck, unit tests) makes scaling curves falsifiable before adding `math_repl` or open-ended `general_doc` adapters (which use the Upfront Rubric Gate). |
| **Storage Stack** | PostgreSQL 17 + `pgvector` (`psycopg` async + HNSW cosine index) | Single ACID store for persistent `session_id` checkpoints, search trees, steering hints, cost/time ledgers, and vector similarity search over normalized failure lessons—crash-safe for overnight runs and contention-free for parallel API workers. |
| **Model & Embedding Layer** | Model-agnostic role slots (`worker_model`, `critic_model`, `probe_model`, `compressor_model`, `escalate_model`) via unified config (LiteLLM / OpenAI-compatible endpoints + native SDK adapters like `google-genai`) | Lets users mix any affordable models—from `Flash-Low` + `Flash-High`, to hybrid frontier BYOK, to local Ollama/vLLM/llama.cpp servers—without changing search or verification code. |
| **Economic Modes** | Dual first-class profiles: **Metered API (BYOK)** and **Overnight Local** | Explicitly separates dollar/rate-limit optimization (parallel fan-out, prefix caching, strict USD cap) from VRAM/wall-clock optimization (low concurrency, KV-cache reuse, crash-safe time/iteration cap). |
| **Interface & Steering** | Headless CLI (`start`, `status`, `pause`, `prune`, `hint`, `resume`) + human-readable live telemetry + structured JSONL/DB event stream | First-class resumable sessions and human steering from day one; the same Postgres state and event feed power Stage 2 MCP server and web tree UI integrations. |

---

## 1. Research Foundations

Five empirical findings from 2024–2026 test-time scaling literature directly govern SmartLLM's architecture:

1. **Difficulty-Conditioned Routing (Snell et al., ICLR 2025):** Fixed search strategies waste compute. On easy problems, aggressive tree/beam search over-optimizes imperfect verifiers and actually *degrades* accuracy as budget grows; simple sequential refinement or shallow sampling works better. On medium-to-hard problems, verifier-guided search beats flat Best-of-N—and routing strategy by estimated difficulty achieves comparable accuracy with up to 4x less compute.
2. **Dynamic Width vs. Depth (AB-MCTS, Inoue et al., NeurIPS 2025):** Pure parallel sampling (Best-of-N) only goes wide, pure iterative refinement only goes deep, and standard MCTS locks branching width. Adaptive Branching MCTS adds a virtual `GEN` action (generate a fresh sibling branch from a node) alongside `CONT` (refine an existing child) and uses a Bayesian model to decide on the fly whether to explore wider or drill deeper.
3. **Hybrid Parallel + Sequential Scaling and Active Probing (S*, Li et al., EMNLP 2025):** Parallel rollouts maximize *coverage*, while execution-grounded iterative debugging maximizes *depth*. For final selection, asking an LLM to statically judge two candidates is noisy; synthesizing **distinguishing inputs** that force candidates to produce different observable outputs—then executing both—dramatically raises selection accuracy.
4. **Generative Verification Scales with Compute (GenRM, Zhang et al.):** Scalar reward models and single-shot LLM judges plateau quickly. Reframing verification as a generative task—where the verifier emits chain-of-thought rationales (and optionally majority-votes across verification passes)—allows verification quality itself to scale with test-time compute.
5. **Representation, Selection, and Reuse (SWE-Search, ICLR 2025; Kim et al., COLM 2026):** Long-horizon agents fail when raw execution logs bloat context windows. Decoupling the loop into **Expander**, **Selector**, and **FeedbackGenerator** roles—and running multi-round grouped tournament selection over distilled trajectory representations rather than raw transcripts—makes multi-step scaling tractable.

---

## 2. High-Level Architecture

SmartLLM separates **search state**, **model calls**, **environment grounding**, and **budget/session control** into four domain-agnostic layers.

### Layer 1: Externalized Search Graph, Sessions & Failure Memory (Postgres + `pgvector`)

Never run an unbounded loop inside a single growing chat transcript. Every model invocation receives a freshly assembled, bounded prompt derived from persistent, crash-safe state (`store=False` on remote APIs):

* **First-Class Sessions (`sessions`):** Every invocation gets a durable `session_id` storing the task specification (including any confirmed open-ended rubric), economic mode (`metered_api` or `overnight_local`), active budget caps (USD, tokens, wall-clock minutes, iterations), lifecycle state (`running`, `paused_user`, `paused_stagnation`, `paused_budget`, `solved`, `stopped`, `failed`), and cumulative spend/time.
* **Search Tree (`search_nodes` + `node_posteriors`):** Each node represents an immutable state snapshot (`git` commit SHA for `code_git`, or content-addressed hash for other domains). Stores `node_id`, `session_id`, `parent_id`, `depth`, `hypothesis`, `strategy_tag`, `status` (`open`, `verified`, `pruned`, `dead_end`), `stagnation_count`, `visit_count`, `distilled_summary`, `diff_stat`, `grounding_json`, and cumulative `tokens_spent`.
* **Separated `GEN` vs. `CONT` Posteriors:** Each node maintains an independent Beta posterior `(gen_alpha, gen_beta)` for the virtual `GEN` action (spawning new siblings from this node) alongside each concrete child's `(cont_alpha, cont_beta)` posterior (refining that child). This keeps new-branch variance separate from refinement progress so a lucky deep refinement does not distort width exploration.
* **Dead-End / Failure Ledger (`failure_lessons` with `vector` index):** Stores normalized `(hypothesis, error_signature, root_cause_lesson, embedding)` entries indexed via HNSW cosine similarity—never raw failing logs. Workers query top-`k` relevant lessons before expanding so parallel, future, and resumed branches do not repeat solved mistakes.
* **Steering Hints & Audit Ledgers (`session_hints`, `cost_ledger`, `session_events`):** Persists human steering hints injected via `hint`, exact per-call token/thought-token/USD/latency records, and an append-only event log powering live CLI telemetry and Stage 2 UI/MCP consumers.

### Layer 2: Model-Agnostic Role Routing

SmartLLM decouples search roles from any single model family or effort tier. All model calls route through a provider-agnostic `ModelClient` (supporting LiteLLM / OpenAI-compatible endpoints as well as native SDK adapters such as `google-genai`) configured via five pluggable role slots in a single config file (`smartllm.toml`):

| Role Slot | Used By | Execution Pattern | Responsibility |
| --- | --- | --- | --- |
| **`worker_model`** | Rollout Workers (Expander) & `CONT` Refiners | Parallel (`N = 4–8` in API mode) or sequential/micro-batch (Local mode) | Generates diverse candidate transitions using orthogonal strategy templates and execution-grounded debugging. |
| **`critic_model`** | Critic / Arbiter (GenRM) & Planner / Triage | Sequential / Grouped Tournament | Estimates task difficulty, scores partial states with CoT critiques, extracts plain-English failure lessons, and runs final tournament selection. |
| **`probe_model`** | Probe Synthesizer (Tier 1) | On tie / multi-pass | Synthesizes adversarial edge cases or distinguishing inputs that force surviving candidates to diverge. |
| **`compressor_model`** | Log / Trajectory Compressor | Async / Low-cost | Strips noisy stack traces, tool logs, and diffs down to minimal `distilled_summary` signal. |
| **`escalate_model`** | Targeted Escalation Worker | Only on stagnation or explicit user approval | Stronger / higher-effort model invoked when `worker_model` stalls on a sub-goal or when the user chooses option (c) at a circuit-breaker pause. |

Every role slot accepts the same uniform configuration fields: `model`, `provider` (or `base_url` + `api_key_env` for OpenAI-compatible endpoints), optional `reasoning_effort` (`minimal` / `low` / `medium` / `high`), optional `temperature`, `max_output_tokens`, and optional `seed`.

**Example Unified Config (`smartllm.toml`):**

```toml
[session]
mode = "metered_api"             # "metered_api" | "overnight_local"
max_usd_budget = 2.00
max_wall_clock_minutes = 60
stagnation_window_k = 3

[models.worker_model]
model = "gemini/gemini-helium"
reasoning_effort = "low"
max_output_tokens = 8192

[models.critic_model]
model = "gemini/gemini-helium"
reasoning_effort = "high"
max_output_tokens = 8192

[models.probe_model]
model = "gemini/gemini-helium"
reasoning_effort = "high"

[models.compressor_model]
model = "gemini/gemini-3.5-flash-lite"
reasoning_effort = "minimal"
max_output_tokens = 2048

[models.escalate_model]
model = "gemini/gemini-4-neon"
reasoning_effort = "high"
```

**Built-In Role Presets:**

| Preset | `worker_model` | `critic_model` / `probe_model` | `compressor_model` | `escalate_model` |
| --- | --- | --- | --- | --- |
| **Flash Effort Split (Example)** | `gemini-helium` (`effort=low`) | `gemini-helium` (`effort=high`) | `gemini-3.5-flash-lite` (`effort=minimal`) | `gemini-4-neon` (`effort=high`) |
| **Hybrid Frontier BYOK** | Fast mid-tier API model (e.g., Flash / Haiku / Mini) | Frontier reasoning model (e.g., Carbon / Opus / o-series) | Ultra-cheap fast API model | Highest-tier frontier reasoning model |
| **Overnight Local** | Local open-weight coder via OpenAI-compatible `base_url` (vLLM / llama.cpp / Ollama) | Same local model (reuses loaded weights/KV prefix) or higher-effort local reasoning model | Small fast local model (7B–14B) or same loaded model | Optional BYOK cloud frontier model (invoked *only* on explicit user resume approval) |

* **Token & Diversity Plumbing:** Every provider adapter normalizes `input_tokens`, `output_tokens`, hidden `thought_tokens` / `reasoning_tokens`, and `cached_tokens` into the cost ledger. Because some reasoning models ignore or deprecate `temperature` when thinking is enabled, SmartLLM enforces parallel candidate diversity primarily via **orthogonal strategy templates** (`minimal_fix`, `structural_refactor`, `alternative_algorithm`, `defensive_guard`), varied Failure Ledger slices, and optional `seed` values—passing `temperature` only when supported by the configured endpoint.

### Dual Economic Modes

SmartLLM explicitly distinguishes two operating regimes rather than pretending cloud APIs and local GPUs share the same bottleneck:

| Dimension | Metered API (BYOK) | Overnight Local |
| --- | --- | --- |
| **Primary Bottleneck** | Dollar spend (`$`) and provider RPM/TPM rate limits | Wall-clock latency and local VRAM / unified RAM |
| **Hard Stopping Caps** | Hard USD cap (`--max-budget`), token cap, optional time cap | Hard wall-clock cap (`--max-minutes`) and/or iteration cap (`--max-iterations`) |
| **Worker Scheduling** | Parallel `GEN` fan-out (`N = 4–8`) gated by async semaphore + RPM/TPM backoff | Low concurrency (`max_concurrency = 1–2`) / sequential micro-batch scheduling to prevent VRAM OOM and throughput collapse |
| **Context & Cache Strategy** | Provider prompt/prefix caching for shared repo context + aggressive Tier 0 filtering before calling `critic_model` | Deterministic shared prompt prefixes to maximize local KV-cache reuse across sibling rollouts and refinements |
| **Resilience & Exit Behavior** | Early stagnation exits to protect wallet; zero silent escalation without budget headroom | Crash-safe per-step Postgres checkpointing so power loss, OOM, or terminal disconnects resume cleanly from the last verified node |

### Layer 3: Tiered Verification Stack

Verification runs in increasing order of compute cost:

* **Tier 0 — Deterministic Grounding & Graded Progress (0 LLM tokens):** Compilers, type checkers, linters, unit tests, symbolic solvers, or structural linters. `GroundingSignal` records **structured partial progress** rather than binary pass/fail:
  * `stage_reached`: `patch_failed` → `syntax_failed` → `build_failed` → `typecheck_failed` → `tests_failed` → `tests_passed`
  * `passed_checks` / `total_checks`
  * `deterministic_score` in `[0.0, 1.0]`
  * Normalized `error_signature` hash (for deduplication, stagnation detection, and Failure Ledger lookup)
  * `diff_lines` (to penalize bloat and reward minimal valid fixes)
  This lets Tier 0 deterministically rank partial failures and forward only the top-`k` candidates to `critic_model`.
* **Tier 1 — Active Probing as Arbiter Evidence:** When multiple candidates pass Tier 0 (or deterministic checks leave edge cases uncovered), `probe_model` constructs inputs/tests where surviving candidates are expected to diverge, then executes both in isolated sandboxes. **Design Safeguard:** Because LLM-synthesized probes can contain buggy assertions, Tier 1 probes do **not** act as hard automatic filters; the probe code plus each candidate's concrete stdout/stderr/exit status are passed as **execution evidence** to the Tier 2 Arbiter.
* **Tier 2 — Generative Tournament Verification:** For final arbitration or ranking partial failures, avoid uncalibrated 1–10 scalar prompts. Run grouped or pairwise tournament elimination where `critic_model` emits an explicit CoT critique (consuming distilled diffs + Tier 0/Tier 1 evidence + any confirmed rubric) and selects the strongest trajectory per group across rounds.

### Layer 4: Anytime Control Loop, Resumable Sessions & Diminishing-Returns Circuit Breaker

The orchestrator executes an interruptible, checkpointed loop keyed by `session_id`:

1. **Preflight & Triage (Root):**
   * For domains without deterministic Tier 0 tests, run the **Upfront Rubric Gate** (Section 3) before spending search compute.
   * Triage classifies task difficulty (`easy` → shallow sequential refinement / small width; `medium`/`hard` → full AB-MCTS) and creates the root snapshot + initial checkpoint.
2. **Select:** Traverse from root via Thompson Sampling over each node's virtual `GEN` Beta posterior vs. each active child's `CONT` Beta posterior (skipping user-pruned or stagnated subtrees).
3. **Assemble Context:** Pull the selected node's `StateRef`, bounded distilled parent trajectory, active human `hint` records, and top-`k` semantically matched lessons from the `pgvector` Failure Ledger—keeping shared prefixes stable for API prompt caching or local KV-cache reuse.
4. **Expand:**
   * If `GEN`: Generate `N` sibling candidates with orthogonal strategy templates inside isolated sandboxes (parallel in `metered_api` mode; serialized/low-concurrency in `overnight_local` mode).
   * If `CONT`: Run targeted execution-grounded refinement on the chosen child using its latest `GroundingSignal` and any newly injected user hints.
5. **Verify & Score:** Run Tier 0 checks.
   * If ≥1 candidate achieves `tests_passed` (and no protected-path violation): run Tier 1 distinguishing probes if multiple pass, then a Tier 2 final audit before marking the session `solved`.
   * Otherwise: rank failures deterministically by `GroundingSignal`, forward only top-`k` to `critic_model` to score partial progress and distill plain-English failure lessons.
6. **Compress, Checkpoint & Backpropagate:** Update `GEN` vs. `CONT` Beta posteriors, persist `distilled_summary`, upsert normalized failure lessons + embeddings, record exact cost/time usage, and emit structured telemetry events. Every iteration commits cleanly so `pause` or crashes never lose work.
7. **Diminishing-Returns Circuit Breaker & Budget Check:**
   * Evaluate hard caps (`max_usd_budget`, `max_total_tokens`, `max_wall_clock_minutes`, `max_iterations`).
   * Evaluate the **Diminishing-Returns Circuit Breaker**: if `K` consecutive iterations (default `K = 3`) fail to:
     1. improve the best Tier 0 pass count (`passed_checks` / `stage_reached`),
     2. uncover any new failing assertion / unseen `error_signature`, **or**
     3. raise the best posterior / critic score above a configured epsilon,
     SmartLLM **auto-pauses** the session (`status = paused_stagnation`), prints a plain-English summary of what has been tried and why progress stalled, and presents **three explicit user actions**:
     * **(a) Stop & Return Best Candidate:** End the session and export the highest-ranked valid patch/artifact so far.
     * **(b) Add Budget & Widen Search:** Resume with extra dollars/time (`resume --add-budget` / `--add-minutes`), forcing a backtrack/fresh `GEN` width expansion (optionally paired with a `hint`).
     * **(c) Escalate to `escalate_model`:** Unlock targeted expansion/refinement using the configured `escalate_model` on the top frontier nodes.

---

## 3. Domain-Agnostic Adapter Interface, `code_git` & Upfront Rubric Gate

Core search code only interacts with `DomainAdapter` (`smartllm/adapters/base.py`):

```python
class DomainAdapter(Protocol):
    @property
    def has_deterministic_tier0(self) -> bool: ...
    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef: ...
    async def isolate_env(self, state: StateRef) -> EnvHandle: ...
    async def release_env(self, env: EnvHandle) -> None: ...
    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef: ...
    async def verify_deterministic(self, env: EnvHandle, state: StateRef) -> GroundingSignal: ...
    async def run_probe(self, env: EnvHandle, state: StateRef, probe: ProbeInput) -> ProbeResult: ...
    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str: ...
```

### Stage 1 `code_git` Adapter Details

* **`has_deterministic_tier0`:** `True` (build, lint, typecheck, and unit tests).
* **`StateRef`:** Immutable `git` commit SHA created on an internal detached ref (`refs/smartllm/<session_id>/<node_id>`) so the user's working branch is never dirtied.
* **`isolate_env`:** Creates a clean `git worktree` under a managed temporary directory and cleans it up in `release_env`.
* **Read-Only Evaluation Boundary:** Evaluation test paths declared in `TaskSpec.protected_paths` are verified unchanged before Tier 0 execution (and mounted read-only in container mode) to block test-tampering reward hacks.
* **Patch Application:** Candidates emit structured unified diffs or file-edit blocks; `apply_candidate` validates protected paths, applies the patch, commits a detached snapshot SHA, and records `diff_stat`.

### Upfront Contract / Rubric Gate (Open-Ended & Non-Verifiable Domains)

When `adapter.has_deterministic_tier0` is `False` (e.g., architecture RFCs, open-ended research synthesis, policy/legal analysis, or creative/technical writing), running blind search over an ungrounded judge degrades quickly into verifier exploitation. Before spending search compute, SmartLLM enforces an **Upfront Rubric Gate**:

1. **Draft Contract:** The Planner proposes **3–5 concrete pass/fail criteria** plus any required verification sources, structural constraints, or falsification checks.
2. **Explicit User Confirmation:** The user edits or confirms the criteria (interactive CLI prompt or `--rubric-file` for headless runs). Search **cannot start** until the rubric is confirmed and persisted onto the session.
3. **Runtime Enforcement:** Structural/citation/format checks run as lightweight Tier 0 lints; remaining criteria govern Tier 1 adversarial falsification probes and Tier 2 GenRM tournament scoring.

---

## 4. Session Lifecycle, Human Steering & Live Telemetry

### Core CLI Session Commands

Every session is addressably persisted by `session_id` (with a convenience pointer to the most recent active session):

```bash
smartllm start --config smartllm.toml --repo . --prompt "Fix race in retry queue" \
    --verify-cmd "pytest -q" --protect "tests/**" --max-budget 1.50
smartllm status <session_id>
smartllm pause <session_id>
smartllm prune <session_id> <node_id>
smartllm hint <session_id> "Check lock ordering in worker_pool.py; avoid global mutex"
smartllm resume <session_id> --add-budget 1.00
smartllm resume <session_id> --add-minutes 120
smartllm resume <session_id> --escalate
```

* **`pause`:** Signals a graceful checkpoint at the end of the current in-flight step and flushes state to Postgres.
* **`prune <node_id>`:** Marks the target node and its descendants `pruned`, removing them from future Thompson Sampling without deleting audit history.
* **`hint "<guidance>"`:** Appends a timestamped steering record to `session_hints` (optionally scoped to a specific `node_id` or globally to the session) that is injected at the top of subsequent worker and critic context assemblies.
* **`resume`:** Extends budget (`--add-budget <usd>` in API mode or `--add-minutes <n>` in local mode), optionally activates `--widen` (force fresh `GEN` exploration) or `--escalate` (switch eligible frontier work to `escalate_model`), and continues from the persisted tree and failure ledger.

### Human-Readable Live Telemetry

Both `smartllm start`/`resume` (streaming CLI/TUI view) and `smartllm status` render a concise, honest status block backed by the structured JSONL/DB event stream:

```text
Session: 8f3a1c20 | Mode: metered_api | Status: RUNNING (iter 7)
Budget : $0.42 / $1.50 | 118.4k tok (49.2k thought) | 04m 18s / 60m 00s
Tree   : 19 explored | 6 pruned | 4 dead-end | 0 verified
Best   : node #14 [tests_failed] Tier0=0.80 (12/15 tests) | Delta(last 3): +0.00
Lessons:
  - [x3] Mutating queue inside callback deadlocks worker lock (node #4, #9, #11)
  - [x2] Retrying on ValueError masks schema validation bug (node #7, #12)
Warning: Stagnation 2/3 — 1 more non-improving iteration triggers circuit-breaker pause.
```

Required telemetry fields on every status snapshot:
1. Cumulative tokens (total + hidden thinking/reasoning tokens), USD spent, and wall-clock time vs. configured caps.
2. Tree node counts: explored vs. pruned / dead-end / verified.
3. Best Tier 0 stage & score achieved so far (plus best `node_id`).
4. Marginal score delta over the recent stagnation window (`last K iterations`).
5. Plain-English distilled failure lessons (top recurring root causes from the Failure Ledger).
6. Explicit stagnation warnings and circuit-breaker countdown / pause prompt.

---

## 5. Failure Modes & Hard Safeguards

* **Verifier Exploitation (Reward Hacking):** Reject patches touching `protected_paths` at Tier 0; instruct `critic_model` to audit diffs for hardcoded outputs, skipped assertions, or vacuous stubs.
* **Diversity Collapse:** Assign orthogonal strategy templates + distinct Failure Ledger slices across `GEN` siblings rather than sampling identical prompts.
* **Sunk-Cost Thrashing:** Per-subtree `stagnation_count` prunes dead subtrees after consecutive non-improving refinements, writes a distilled architectural dead-end lesson, and forces a backtrack.
* **Wheel-Spinning / Capability Ceiling Burn:** The session-level **Diminishing-Returns Circuit Breaker** auto-pauses after `K` consecutive flat iterations (no Tier 0 pass-count gain, no new failing assertions uncovered, no posterior gain) and hands control back to the user with explicit Stop / Widen / Escalate choices.
* **Overnight Crash or Local OOM:** Atomic per-step Postgres checkpointing + low-concurrency scheduling in `overnight_local` mode ensures sessions resume cleanly without redoing completed nodes.

---

## 6. Evaluation & Benchmarking Plan

Evaluate on a fixed suite of 20–50 verifiable `code_git` tasks (e.g., deterministic subset of SWE-bench Verified or curated repo bugfixes) under **two separate matched-budget regimes**:

* **Metered API Regime (Dollar-Matched):** Strictly matched total USD spend (accounting for input, output, cached, and hidden thinking/reasoning tokens across all role slots).
* **Overnight Local Regime (Wall-Clock-Matched):** Strictly matched wall-clock compute minutes on identical local hardware/server configuration.

**Baselines & Diagnostics:**
1. **Baselines:** Single-pass `worker_model`, single-pass `critic_model`/`escalate_model`, naive parallel Best-of-N (`worker_model` + Tier 0 filter), sequential-only self-debugging, and **SmartLLM Hybrid** (AB-MCTS + Failure Ledger + Tier 0/1/2 + circuit breaker).
2. **Diagnostic Split:** Log both **Oracle Pass@Tree** (did *any* generated node solve the task?) and **Selected Pass@1** (did the Arbiter pick a valid solution?) to separate exploration bottlenecks from verification bottlenecks.
3. **Scaling Curves:** Plot `Pass Rate vs. Cumulative USD` (API mode), `Pass Rate vs. Wall-Clock Minutes` (local mode), and `Pass Rate vs. Total Tokens (incl. thought tokens)` across 1x, 4x, 16x, and 64x budgets, plus circuit-breaker precision (how often auto-pauses saved budget on unsolvable tasks vs. stopping solvable ones prematurely).

---

## 7. Stage 1 MVP Scope & Implementation Roadmap (Slices)

Stage 1 delivers an end-to-end usable harness for `code_git` incorporating all core framing pillars:
* **(a) Resumable Sessions & Circuit Breaker:** Persistent `session_id` checkpointing, hard USD / wall-clock / iteration caps, diminishing-returns auto-pause with `(a) stop / (b) widen / (c) escalate`, and full CLI steering (`start`, `status`, `pause`, `prune`, `hint`, `resume`).
* **(b) Unified Model-Role Config & Dual Economic Modes:** Single config file (`smartllm.toml`) defining `worker_model`, `critic_model`, `probe_model`, `compressor_model`, and `escalate_model` over LiteLLM / OpenAI-compatible endpoints (plus native Gemini adapter), with `metered_api` and `overnight_local` presets.
* **(c) Human-Readable Live Telemetry:** Concise CLI status view + structured JSONL/DB event stream surfacing spend/time, tree progress, marginal delta, distilled lessons, and stagnation warnings.
* **(d) `code_git` Adapter & Matched-Budget Benchmarks:** Isolated `git worktree` sandboxes with protected evaluation paths, plus benchmark runners tracking both dollar-matched (API) and wall-clock-matched (local) budgets.

**Implementation Slices:**

1. **Slice 1 — Sessions, Storage & Schema (`memory/postgres.py`, `migrations/001_initial_schema.sql`):** Async `psycopg` pool, `session_id` lifecycle & checkpoint persistence, `session_hints`, tree CRUD, separated `GEN`/`CONT` posterior updates, `pgvector` HNSW failure-lesson retrieval, cost/time & event ledgers.
2. **Slice 2 — Unified Role Config, Model Clients & Economic Modes (`config.py`, `providers/*`, `core/router.py`, `core/budget.py`):** `smartllm.toml` loader for the 5 pluggable role slots, OpenAI-compatible / LiteLLM client + native `google-genai` client, dual-mode concurrency/caching scheduler (`metered_api` vs `overnight_local`), token/thought-token/USD/wall-clock ledger, and diminishing-returns circuit breaker.
3. **Slice 3 — `code_git` Domain Adapter (`adapters/code_git.py`):** Detached git snapshot refs, async `git worktree` lifecycle, protected-path enforcement, unified diff application, Tier 0 command execution & graded `GroundingSignal` parsing (plus `has_deterministic_tier0` contract for future Rubric Gate adapters).
4. **Slice 4 — AB-MCTS & Tiered Verifiers (`core/ab_mcts.py`, `verifiers/*`):** Thompson Sampling over `GEN` vs `CONT` Beta posteriors, user/stagnation pruning, Tier 0 ranking, Tier 1 distinguishing probe synthesizer/executor (`ProbeEvidence`), Tier 2 GenRM grouped tournament.
5. **Slice 5 — Resumable Orchestrator, Steering CLI, Telemetry & Eval Harness (`core/orchestrator.py`, `interface/*`, `eval/harness.py`):** End-to-end checkpointed loop with circuit-breaker prompts, `start/status/pause/prune/hint/resume` CLI commands, live human-readable telemetry renderer, and dual-regime (USD-matched + wall-clock-matched) benchmark harness.
