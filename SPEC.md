# SPEC: SmartLLM Stage 1 — Part 1 (Slices 1–3)

> **Audience**: Shared contract for `@architect`, `@implementer`, blind `@tester`, and read-only `@reviewer`.
> Blind `@tester` will author edge-case, gate, live smoke, and post-merge integration tests strictly from this document and the files listed in `public_interfaces`.

---

## 1. Goal & Scope

- **Problem**: Implement the foundational storage, model-agnostic provider/routing/budget engine, and `code_git` execution sandbox for SmartLLM v0.2 so everyday users get unbounded, resumable, crash-safe test-time compute across cloud BYOK or local models.
- **Goals (Part 1 — Slices 1–3 only)**:
  - **Slice 1 (`slice-1-storage`)**: Async PostgreSQL 17 + `pgvector` persistence (`migrations/001_initial_schema.sql`, `smartllm/memory/postgres.py`) with idempotent migrations, parameterized `vector(D)` dimension stored in `schema_meta`, crash-safe atomic step checkpointing, recursive subtree pruning, separated `GEN`/`CONT` Beta posteriors, cross-process `pause_requested`, session hints, cost/event ledgers, and HNSW cosine similarity retrieval over `failure_lessons`.
  - **Slice 2 (`slice-2-providers-router-budget`)**: Pydantic v2 `smartllm.toml` loader + 3 presets (`smartllm/config.py`), stateless OpenAI-compatible and Google Gemini Interactions API `ModelClient`s + `EmbeddingClient`s (`smartllm/providers/*`), dual-mode (`metered_api` vs `overnight_local`) `EffortRouter` with orthogonal templates and byte-stable prompt prefixes (`smartllm/core/router.py`), and `BudgetController` + `StagnationCircuitBreaker` (`smartllm/core/budget.py`).
  - **Slice 3 (`slice-3-code-git`)**: Real `CodeGitAdapter` (`smartllm/adapters/code_git.py`) with detached `refs/smartllm/<session_id>/<node_id>` snapshots, isolated `git worktree` lifecycle with guaranteed teardown, read-only `protected_paths` enforcement (pre-apply glob check + pre-verify SHA256 hash check), graded Tier 0 execution & error-signature normalization, and isolated `run_probe` execution.
- **Non-Goals (Explicitly Deferred to Part 2 — Slices 4–5)**:
  - Do **not** implement the full AB-MCTS search loop (`smartllm/core/orchestrator.py`), Tier 1/2 LLM verifiers (`smartllm/verifiers/*`), full CLI subcommands (`smartllm/interface/cli.py`), or benchmark runner (`smartllm/eval/harness.py`).

### Non-Negotiable Architectural Invariants
1. **No Growing Chat Transcripts**: Every provider call in `smartllm/providers/` is stateless (`store=False` for `google-genai`) and built from bounded inputs with byte-stable `shared_prefix` ordering.
2. **Strict Domain Isolation**: `smartllm/memory/` and `smartllm/core/` MUST NOT import `subprocess`, `git`, `docker`, or `pytest`. Only `smartllm/adapters/code_git.py` touches git and subprocess execution.
3. **Immutable Detached Snapshots**: Every candidate in `code_git` commits to a detached ref (`refs/smartllm/<session_key>/<node_key>`) inside an isolated `git worktree`. Never mutate the host repo's `HEAD` or working tree; always tear down worktrees in `try/finally`.
4. **Read-Only Evaluation Boundary**: Reject any candidate patch touching `TaskSpec.protected_paths` before Tier 0 execution, and verify protected-path SHA256 hashes remain byte-identical prior to running verification commands.
5. **Separated `GEN` vs. `CONT` Posteriors**: `gen_alpha`/`gen_beta`/`gen_pulls` and `cont_alpha`/`cont_beta`/`cont_pulls` are stored and updated independently.
6. **Full Token & Cost Accounting**: Normalize `input_tokens`, `output_tokens`, `thought_tokens` (`reasoning_tokens`), `cached_tokens`, `usd_cost`, and `latency_ms` on every response across all 5 role slots.
7. **Crash-Safe Checkpointing & Cross-Process Pause Flag**: `checkpoint_step` commits all updates in one atomic Postgres transaction; `sessions.pause_requested` persists across connections/processes.

---

## 2. Public Interfaces & Contracts

### Frozen `public_interfaces` (Read-Only to `@implementer`)

1. **`smartllm/types.py`**: Core enums (`EconomicMode`, `SessionStatus`, `EffortLevel`, `RoleSlot`, `Role`, `ROLE_TO_SLOT`, `DifficultyTier`, `NodeStatus`, `ActionOrigin`, `VerificationStage`, `STAGE_ORDER`) and dataclasses (`RubricCriterion`, `TaskSpec`, `StateRef`, `EnvHandle`, `ModelOutput`, `DiffStat`, `GroundingSignal`, `ProbeInput`, `ProbeResult`, `ProbeEvidence`, `NodePosterior`, `SearchNode`, `SessionRecord`, `SessionHint`, `FailureLesson`, `UsageRecord`, `SessionEvent`, `RunResult`).
2. **`smartllm/memory/models.py`**: `StorageError`, `SchemaDimensionMismatchError`, `SessionNotFoundError`, `NodeNotFoundError`, `SessionCaps`, `FailureLessonMatch`, `StepCheckpoint`.
3. **`smartllm/memory/store.py`**: `SearchStore` and `FailureLedger` `Protocol`s.
4. **`smartllm/providers/base.py`**: `EmbeddingTask`, `ProviderError`, `RateLimitError`, `ModelPricing`, `ModelRequest`, `ModelResponse`, `ModelClient`, `EmbeddingClient`.
5. **`smartllm/adapters/base.py`**: `ProtectedPathViolationError`, `DomainAdapter` `Protocol`.

Shared test fakes committed in baseline: `tests/fakes.py` (`MockModelClient`, `MockEmbeddingClient`, `deterministic_embedding`).

---

### Slice 1 Contract: `migrations/001_initial_schema.sql` & `smartllm/memory/postgres.py`

- **Schema (`migrations/001_initial_schema.sql`)**:
  - Uses placeholder `{{EMBEDDING_DIM}}` (substituted only with a validated positive integer `D`, default `1536`).
  - Enables `CREATE EXTENSION IF NOT EXISTS vector;` and `CREATE EXTENSION IF NOT EXISTS pgcrypto;`.
  - Creates tables with `IF NOT EXISTS`:
    - `schema_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)` — persists `('embedding_dim', '<D>')`.
    - `sessions` — `session_id UUID PRIMARY KEY`, `task_id TEXT NOT NULL`, `domain TEXT NOT NULL`, `task_spec_json JSONB NOT NULL`, `rubric_json JSONB NOT NULL DEFAULT '[]'::jsonb`, `mode TEXT NOT NULL CHECK (mode IN ('metered_api', 'overnight_local'))`, `difficulty_tier TEXT`, `status TEXT NOT NULL CHECK (status IN ('running', 'paused_user', 'paused_stagnation', 'paused_budget', 'solved', 'stopped', 'failed'))`, `pause_requested BOOLEAN NOT NULL DEFAULT FALSE`, `stop_reason TEXT`, `best_node_id UUID`, `max_usd_budget DOUBLE PRECISION NOT NULL`, `max_total_tokens BIGINT NOT NULL`, `max_wall_clock_minutes DOUBLE PRECISION NOT NULL`, `max_iterations INTEGER NOT NULL`, `stagnation_window_k INTEGER NOT NULL`, `spent_tokens BIGINT NOT NULL DEFAULT 0`, `spent_thought_tokens BIGINT NOT NULL DEFAULT 0`, `spent_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0`, `active_compute_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0`, `iterations_completed INTEGER NOT NULL DEFAULT 0`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.
    - `search_nodes` — `node_id UUID PRIMARY KEY`, `session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE`, `parent_id UUID REFERENCES search_nodes(node_id) ON DELETE CASCADE`, `depth INTEGER NOT NULL DEFAULT 0`, `state_ref TEXT NOT NULL`, `state_meta_json JSONB NOT NULL DEFAULT '{}'::jsonb`, `hypothesis TEXT NOT NULL DEFAULT ''`, `strategy_tag TEXT NOT NULL DEFAULT 'root'`, `action_origin TEXT NOT NULL DEFAULT 'root'`, `status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'verified', 'pruned', 'dead_end'))`, `visit_count INTEGER NOT NULL DEFAULT 0`, `stagnation_count INTEGER NOT NULL DEFAULT 0`, `distilled_summary TEXT NOT NULL DEFAULT ''`, `diff_stat_json JSONB NOT NULL DEFAULT '{}'::jsonb`, `grounding_json JSONB`, `critic_score DOUBLE PRECISION`, `tokens_spent BIGINT NOT NULL DEFAULT 0`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.
    - `node_posteriors` — `node_id UUID PRIMARY KEY REFERENCES search_nodes(node_id) ON DELETE CASCADE`, `gen_alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0`, `gen_beta DOUBLE PRECISION NOT NULL DEFAULT 1.0`, `gen_pulls INTEGER NOT NULL DEFAULT 0`, `cont_alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0`, `cont_beta DOUBLE PRECISION NOT NULL DEFAULT 1.0`, `cont_pulls INTEGER NOT NULL DEFAULT 0`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.
    - `failure_lessons` — `lesson_id UUID PRIMARY KEY`, `session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE`, `domain TEXT NOT NULL`, `hypothesis TEXT NOT NULL`, `error_signature TEXT NOT NULL`, `root_cause_lesson TEXT NOT NULL`, `embedding_model TEXT NOT NULL`, `embedding vector({{EMBEDDING_DIM}}) NOT NULL`, `occurrence_count INTEGER NOT NULL DEFAULT 1`, `node_ids UUID[] NOT NULL DEFAULT '{}'::uuid[]`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`, `UNIQUE (session_id, error_signature)`. Plus HNSW cosine index `USING hnsw (embedding vector_cosine_ops)`.
    - `session_hints` — `hint_id UUID PRIMARY KEY`, `session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE`, `node_id UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL`, `guidance TEXT NOT NULL`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.
    - `cost_ledger` — `entry_id UUID PRIMARY KEY DEFAULT gen_random_uuid()`, `session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE`, `node_id UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL`, `role_slot TEXT NOT NULL`, `role TEXT NOT NULL`, `provider TEXT NOT NULL`, `model TEXT NOT NULL`, `effort_level TEXT`, `input_tokens INTEGER NOT NULL DEFAULT 0`, `output_tokens INTEGER NOT NULL DEFAULT 0`, `thought_tokens INTEGER NOT NULL DEFAULT 0`, `cached_tokens INTEGER NOT NULL DEFAULT 0`, `total_tokens INTEGER NOT NULL DEFAULT 0`, `usd_cost DOUBLE PRECISION NOT NULL DEFAULT 0.0`, `latency_ms INTEGER NOT NULL DEFAULT 0`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.
    - `session_events` — `seq_id BIGSERIAL PRIMARY KEY`, `session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE`, `node_id UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL`, `event_type TEXT NOT NULL`, `payload_json JSONB NOT NULL DEFAULT '{}'::jsonb`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`.

- **`PostgresSearchStore` Behavioral Contract**:
  - Uses `psycopg_pool.AsyncConnectionPool` with `configure` callback registering `pgvector.psycopg.register_vector_async` on each connection (after `CREATE EXTENSION IF NOT EXISTS vector` exists, or registers gracefully on first query if extension wasn't yet installed before `init_schema`).
  - `init_schema(migration_path=DEFAULT_MIGRATION_PATH, *, embedding_dim=None)`:
    - Uses `dim = embedding_dim or self._embedding_dim`; validates `dim > 0`.
    - Checks if `schema_meta` already has `embedding_dim`: if present and `int(existing) != dim`, raises `SchemaDimensionMismatchError(expected_dim=dim, actual_dim=int(existing))`.
    - Executes migration idempotently and upserts `schema_meta('embedding_dim', str(dim))`, then ensures pgvector types are registered on the pool.
  - `create_session` / `get_session` / `update_session_status` / `extend_session_budget`:
    - `get_session` returns `None` if absent; `update_session_status` and `extend_session_budget` raise `SessionNotFoundError` if absent.
    - `extend_session_budget` rejects negative deltas with `ValueError`; increments caps and clears `pause_requested` when `clear_pause_requested=True`.
  - `set_pause_requested(session_id, requested)` / `is_pause_requested(session_id)`:
    - Raises `SessionNotFoundError` if `session_id` does not exist. Persists across separate connections/store instances.
  - `add_node(node)`:
    - Atomically inserts into `search_nodes` AND initializes `node_posteriors(node_id)` with `(1.0, 1.0, 0, 1.0, 1.0, 0)`.
  - `prune_subtree(node_id)`:
    - Raises `NodeNotFoundError` if `node_id` does not exist.
    - Uses `WITH RECURSIVE` CTE to mark `node_id` and all descendants `status = 'pruned'` and returns all pruned `UUID`s.
  - `update_gen_posterior(node_id, reward)` / `update_cont_posterior(node_id, reward)`:
    - Raises `NodeNotFoundError` if `node_id` does not exist.
    - Clamps `reward` to `[0.0, 1.0]`.
    - `update_gen_posterior` modifies ONLY `gen_alpha`, `gen_beta`, `gen_pulls`; `update_cont_posterior` modifies ONLY `cont_alpha`, `cont_beta`, `cont_pulls`.
  - `checkpoint_step(checkpoint: StepCheckpoint) -> SessionRecord`:
    - Executes ALL mutations inside a single DB transaction:
      1. Verifies `checkpoint.session_id` exists (else raises `SessionNotFoundError`).
      2. If `checkpoint.node is not None`, inserts node + default posterior if not already present.
      3. Updates `search_nodes` fields (`status`, `grounding_json`, `critic_score`, `distilled_summary`, `stagnation_count`, `visit_count = visit_count + visit_count_delta`, `tokens_spent = tokens_spent + node_tokens_delta`). Raises `NodeNotFoundError` if `checkpoint.node_id` does not exist.
      4. If `checkpoint.posterior_action` and `checkpoint.posterior_reward is not None`, updates `gen` or `cont` posterior on `checkpoint.posterior_target_node_id or checkpoint.node_id`.
      5. Inserts each `UsageRecord` in `checkpoint.usage_records` into `cost_ledger`.
      6. Upserts each `FailureLesson` in `checkpoint.failure_lessons` into `failure_lessons` (validating vector length == `self._embedding_dim`).
      7. Appends each `SessionEvent` in `checkpoint.events` into `session_events`.
      8. Updates `sessions` totals (`spent_tokens`, `spent_thought_tokens`, `spent_usd`, `active_compute_seconds`, `iterations_completed`, `best_node_id` if provided, `updated_at = NOW()`).
    - **Atomicity Invariant**: If ANY step fails (e.g., invalid `posterior_target_node_id` or bad embedding dimension), Postgres rolls back the ENTIRE transaction leaving zero partial rows or incremented totals.
  - `upsert_lesson(lesson)` / `query_similar(session_id, domain, query_embedding, top_k=5)`:
    - Validates `len(embedding) == self._embedding_dim` (raises `ValueError` otherwise).
    - On `(session_id, error_signature)` conflict: increments `occurrence_count = failure_lessons.occurrence_count + EXCLUDED.occurrence_count`, merges deduplicated `node_ids`, updates `root_cause_lesson` and `embedding`.
    - `query_similar` returns up to `top_k` `FailureLessonMatch` ordered by ascending cosine distance (`embedding <=> query_vector`), filtered strictly to `session_id` and `domain`.

---

### Slice 2 Contract: `config.py`, `providers/*`, `core/router.py`, `core/budget.py`

- **`smartllm/config.py`**:
  - `load_config(path)`: reads TOML via `tomllib`, validates into `SmartLLMConfig`. Raises `FileNotFoundError` if missing, `pydantic.ValidationError` on invalid schema.
  - `preset_config(name)`: returns fully populated `SmartLLMConfig` for `"flash_effort_split"`, `"hybrid_frontier_byok"`, `"overnight_local"`:
    - `flash_effort_split`: `mode=METERED_API`, `worker_model` (`gemini-helium`, `effort=low`, `supports_temperature_with_thinking=False`), `critic_model`/`probe_model` (`gemini-helium`, `effort=high`, `supports_temperature_with_thinking=False`), `compressor_model` (`gemini-3.5-flash-lite`, `effort=minimal`, `supports_temperature_with_thinking=False`), `escalate_model` (`gemini-4-neon`, `effort=high`, `supports_temperature_with_thinking=False`).
    - `hybrid_frontier_byok`: `mode=METERED_API`, fast worker + frontier critic/probe/escalate across configurable endpoints.
    - `overnight_local`: `mode=OVERNIGHT_LOCAL`, OpenAI-compatible `base_url` (`http://localhost:11434/v1`), `concurrency.max_concurrency=1`, `max_usd_budget=0.0`, `max_wall_clock_minutes=480.0`, local embeddings (`dimensions=768`).
  - `SmartLLMConfig.effective_max_concurrency()`: returns `min(self.concurrency.max_concurrency, 2)` in `OVERNIGHT_LOCAL` mode; `self.concurrency.max_concurrency` in `METERED_API` mode.

- **`smartllm/providers/openai_compat.py` (`OpenAICompatModelClient`)**:
  - Stateless single-turn chat completions call (`messages=[optional system, user(request.assembled_prompt())]`).
  - Omits `temperature` from request kwargs whenever `request.temperature is None` OR (`not self._supports_temperature_with_thinking` and `request.effort is not None`).
  - Includes `reasoning_effort=request.effort.value` when `request.effort is not None`, `seed` when set, `max_tokens=request.max_output_tokens`.
  - Extracts `reasoning_content` from response message (`getattr(msg, "reasoning_content", None)` or `model_extra` dict).
  - Extracts `usage`: `input_tokens = prompt_tokens`, `output_tokens = completion_tokens`, `thought_tokens = completion_tokens_details.reasoning_tokens` (0 if absent), `cached_tokens = prompt_tokens_details.cached_tokens` (0 if absent), `usd_cost` via `ModelPricing`, `latency_ms >= 0`.
  - Maps HTTP 429 / `openai.RateLimitError` to `smartllm.providers.base.RateLimitError` preserving `retry_after_seconds` from headers if available.

- **`smartllm/providers/google_genai.py` (`GoogleGenAIModelClient` & `resolve_gemini_thinking_level`)**:
  - `resolve_gemini_thinking_level(model, effort)`: returns `"low"` if `effort is EffortLevel.MINIMAL` and `"flash-lite"` not in `model.lower()`, else `effort.value`.
  - Calls `client.interactions.create(model=request.model, input=request.assembled_prompt(), store=False, ...)` (via `asyncio.to_thread` for sync SDK client, or `await` if async/coro).
  - Builds `generation_config`: sets `thinking_level` when `request.effort is not None`, `max_output_tokens`, optional `seed`; **omits `temperature`** whenever `request.effort is not None` (deprecated on Gemini thinking models).
  - Extracts `usage`: `total_input_tokens`, `total_output_tokens`, `total_thought_tokens`, `total_cached_tokens` (defaulting `None` to `0`), computes `usd_cost` via `ModelPricing`, records `latency_ms >= 0`.
  - Extracts text from `interaction.output_text` (or falls back to concatenating `model_output` text steps), and optional thought summary into `reasoning_content`.
  - Maps 429 / `RESOURCE_EXHAUSTED` errors to `RateLimitError`.

- **`smartllm/providers/embeddings.py`**:
  - `l2_normalize(vector)`: returns unit-norm `tuple[float, ...]` (zeros tuple if norm == 0.0; empty tuple if empty).
  - `GoogleGenAIEmbeddingClient.embed(text, task)`: calls `embed_content(model=..., contents=text, config=...)` with `output_dimensionality=self.dimensions` and task mapping (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY` for `gemini-embedding-001`), returns L2-normalized tuple of length `self.dimensions`.
  - `OpenAICompatEmbeddingClient.embed(text, task)`: calls `embeddings.create(model=..., input=text, dimensions=...)` (omitting `dimensions` if server rejects or passing when supported), returns L2-normalized tuple of length `self.dimensions`.

- **`smartllm/core/router.py` (`EffortRouter`, `build_stable_prompt_prefix`)**:
  - `build_stable_prompt_prefix(task, hints)`: deterministic byte-stable string combining `task_id`, `domain`, `prompt`, sorted `rubric_criteria`, sorted `protected_paths`, and `hints` sorted by `(created_at, str(hint_id))`. Identical inputs MUST yield byte-identical output.
  - `build_request(role, prompt, ..., allow_escalation=False)`:
    - Maps `role` → `RoleSlot` via `ROLE_TO_SLOT`, looks up `RoleModelConfig`.
    - For `Role.ESCALATION_WORKER`: raises `EscalationBlockedError` if `not allow_escalation` OR (when `budget_controller` is attached and `config.session.mode == EconomicMode.METERED_API` and `not budget_controller.has_escalation_headroom()`).
    - Drops `temperature` on `ModelRequest` if `not role_cfg.supports_temperature_with_thinking` and `role_cfg.reasoning_effort is not None`.
  - `build_gen_requests(task, node_context, *, branch_width, failure_lessons=(), hints=(), node_id=None)`:
    - Returns `branch_width` `ModelRequest`s (raises `ValueError` if `branch_width <= 0`).
    - Every request shares the **exact byte-identical `shared_prefix`** from `build_stable_prompt_prefix(task, hints)`.
    - Cycles through `DEFAULT_STRATEGY_TEMPLATES` (`minimal_fix`, `structural_refactor`, `alternative_algorithm`, `defensive_guard`) and rotates distinct subsets of `failure_lessons` across siblings so prompts diverge cleanly.
  - `invoke(...)` & `fan_out(requests)`:
    - Concurrency bounded by `asyncio.Semaphore(self.effective_concurrency())`.
    - Retries `RateLimitError` up to `config.concurrency.max_retries` times using `sleep_fn(delay)` where `delay = err.retry_after_seconds if err.retry_after_seconds is not None else min(base * (2 ** attempt), max_backoff)`. Re-raises `RateLimitError` if retries are exhausted.
    - Records usage on `budget_controller` if attached.

- **`smartllm/core/budget.py` (`BudgetController`, `StagnationCircuitBreaker`)**:
  - `BudgetController`:
    - `record_usage(usage)` adds `usage.total_tokens`, `usage.thought_tokens`, `usage.cached_tokens`, `usage.usd_cost`.
    - `add_active_compute_seconds(seconds)` raises `ValueError` if `seconds < 0`; accumulates active compute time (excluding paused intervals).
    - `extend_budget(...)` raises `ValueError` if any delta `< 0`; increases caps.
    - `has_escalation_headroom(min_usd_headroom=0.05)`: returns `False` if `snapshot().exhausted`; in `METERED_API` mode with `max_usd_budget > 0`, also requires `(max_usd_budget - total_usd) >= min_usd_headroom`.
    - `snapshot()` checks hard caps in deterministic priority order:
      1. `usd_budget_exhausted`: `caps.max_usd_budget > 0 and total_usd >= caps.max_usd_budget`
      2. `token_budget_exhausted`: `total_tokens >= caps.max_total_tokens`
      3. `wall_clock_exhausted`: `active_compute_seconds >= caps.max_wall_clock_minutes * 60.0`
      4. `max_iterations_reached`: `iterations >= caps.max_iterations`
  - `StagnationCircuitBreaker`:
    - Validates `window_k >= 1` and `epsilon >= 0.0` (raises `ValueError` otherwise).
    - On `observe(signal)`:
      - Tracks whether progress occurred:
        1. `stage_improved`: `best_stage is None` or `STAGE_ORDER[signal.stage_reached] > STAGE_ORDER[best_stage]`, OR (`signal.stage_reached == best_stage` and `signal.passed_checks > best_passed_checks`).
        2. `new_assertion_uncovered`: any non-empty `sig` in `signal.error_signatures` is not in `seen_error_signatures` **AND** (`best_stage is None` or `STAGE_ORDER[signal.stage_reached] >= STAGE_ORDER[best_stage]`).
        3. `score_improved`: `signal.best_score > best_score + epsilon`.
      - Updates high-water marks (`best_stage`, `best_passed_checks`, `best_score`) and records eligible `error_signatures` (at `stage_reached >= best_stage` before or after update).
      - If ANY of (1), (2), (3) is True: `stagnant_iterations = 0`, `tripped = False`.
      - Else: `stagnant_iterations += 1`, `tripped = stagnant_iterations >= window_k`.
    - `reset()` sets `stagnant_iterations = 0` and `tripped = False` while keeping high-water marks.

---

### Slice 3 Contract: `smartllm/adapters/code_git.py` (`CodeGitAdapter`)

- `domain_name == "code_git"`, `has_deterministic_tier0 == True`.
- `snapshot_initial_state(task)`:
  - Validates `task.repo_path` is a valid git repository (raises `ValueError` otherwise).
  - Resolves `task.base_ref` to full 40-char commit SHA; creates detached ref `refs/smartllm/<session_key>/root` pointing to that SHA without modifying `HEAD` or working tree files.
  - Hashes all existing files matching `task.protected_paths` globs (POSIX relative paths) using SHA256 and stores `repo_path`, `session_key`, `verify_commands`, `protected_paths`, `protected_hashes` in `StateRef.metadata`.
- `isolate_env(state)` / `release_env(env)`:
  - `isolate_env` creates a fresh detached git worktree under `worktree_root` (or temp dir) at `state.ref_id` and returns `EnvHandle`.
  - `release_env` removes the worktree cleanly (`git worktree remove --force`), deletes residual directory if present, and runs `git worktree prune`; safe to call repeatedly (idempotent).
- `apply_candidate(env, output)`:
  - Extracts patch from `output.patch_text` if non-empty, else `output.raw_text`.
  - Supports **both** unified diffs (`--- a/...` / `+++ b/...`) AND structured file-edit blocks (`<<<FILE relative/path>>>\n<content>\n<<<END>>>`).
  - Extracts all touched paths BEFORE mutating the worktree. Rejects any path containing `..` or absolute paths or matching any glob in `protected_paths`.
  - On protected-path violation: leaves worktree clean, does NOT commit, returns `StateRef(ref_id=env.state_ref.ref_id, domain="code_git", metadata={..., "protected_path_violation": True, "violated_paths": [...], "patch_error": ...})`.
  - On empty or malformed/non-applying patch: restores worktree cleanly (`git reset --hard` + `git clean -fd`), does NOT commit, returns `StateRef(ref_id=env.state_ref.ref_id, domain="code_git", metadata={..., "patch_failed": True, "patch_error": ...})`.
  - On clean apply: computes `DiffStat` (`files_changed`, `insertions`, `deletions`, `changed_paths`), stages only explicitly touched candidate paths (`git add -A -- <paths>` so test-runner caches are never staged), commits inside the detached worktree with local git author config (never modifying global git config), writes detached ref `refs/smartllm/<session_key>/<node_key>`, and returns new `StateRef` with the new commit SHA + `diff_stat` in metadata.
- `verify_deterministic(env, state)`:
  - If `state.metadata.get("protected_path_violation")`: returns `GroundingSignal(passed_all=False, stage_reached=VerificationStage.PATCH_FAILED, deterministic_score=0.0, protected_path_violation=True, error_signature=..., error_excerpt=...)` immediately without running commands.
  - If `state.metadata.get("patch_failed")`: returns `GroundingSignal(passed_all=False, stage_reached=VerificationStage.PATCH_FAILED, deterministic_score=0.0, error_signature=..., error_excerpt=...)` immediately.
  - Before running any command, recomputes SHA256 hashes of all `protected_paths` files inside `env.workdir` (ignoring `.git`, `__pycache__`, and `.pytest_cache` directories) and compares against `protected_hashes` (also rejecting any newly added or deleted files matching `protected_paths`): on mismatch, returns `protected_path_violation=True` immediately without running commands.
  - Executes each command in `verify_commands` inside `env.workdir` (with `PYTHONDONTWRITEBYTECODE=1`) and `command_timeout_seconds` timeout. On timeout, MUST terminate subprocesses with bounded fallback timeouts so Windows sandboxes never hang: call `proc.kill()`, run any optional `taskkill /F /T /PID <pid>` with `timeout=2.0` (suppressing errors/timeouts), drain `proc.communicate(timeout=2.0)` with fallback pipe close (`proc.stdout.close()` / `proc.stderr.close()`), and return `timed_out=True` promptly.
  - Classifies `stage_reached`, `passed_checks`, `total_checks`, `deterministic_score` in `[0.0, 1.0]`:
    - Timeout → `timed_out=True`, `passed_all=False`, `stage_reached=VerificationStage.TESTS_FAILED`, `deterministic_score=0.0`.
    - `SyntaxError` / `IndentationError` → `SYNTAX_FAILED` (`0.1`).
    - Collection `ImportError` / `ModuleNotFoundError` / build failure → `BUILD_FAILED` (`0.2`).
    - `mypy` / `pyright` typecheck failure → `TYPECHECK_FAILED` (`0.35`).
    - Pytest summary parsed (`N passed`, `M failed`, `E error`): all commands exit 0 → `TESTS_PASSED`, `passed_all=True`, `deterministic_score=1.0`; partial pass (`passed > 0`, `total > 0`) → `TESTS_FAILED`, `deterministic_score = round(0.4 + 0.55 * (passed / total), 4)`; 0 passed → `TESTS_FAILED`, `deterministic_score = 0.4`.
  - Computes stable 16-char hex SHA256 `error_signature` normalizing away temp workdir paths and memory addresses.
- `run_probe(env, state, probe)`:
  - Creates a **separate** isolated worktree from `state.ref_id` via `isolate_env(state)` and ALWAYS calls `release_env(probe_env)` in `try/finally`.
  - Writes `probe.payload` to `.smartllm_probe_<safe_id>.py` inside `probe_env.workdir`, executes `probe.command` (default: `f"{sys.executable} -m pytest -q .smartllm_probe_{safe_id}.py"`) with `probe.timeout_seconds`, and returns `ProbeResult` without modifying `env.workdir` or `state.ref_id`.
- `render_for_critic(parent, child, signal)`:
  - Returns bounded string containing `git diff --stat`, truncated unified diff between `parent.ref_id` and `child.ref_id`, and graded `GroundingSignal` summary.

---

## 3. Error Semantics

| Condition | Expected Error / Return | Recovery / Side Effects |
| :--- | :--- | :--- |
| `init_schema` with conflicting `embedding_dim` | `SchemaDimensionMismatchError` | No schema modification |
| Missing `session_id` on status/pause/extend/checkpoint | `SessionNotFoundError` | Transaction rolled back |
| Missing `node_id` on prune/posterior/checkpoint | `NodeNotFoundError` | Transaction rolled back |
| Failure inside `checkpoint_step` | Propagates exception | Full Postgres rollback, zero partial state |
| Negative budget/time extension | `ValueError` | Caps unchanged |
| Escalation without `allow_escalation=True` or USD headroom | `EscalationBlockedError` | No provider call made |
| Provider HTTP 429 | `RateLimitError` retried up to `max_retries` | Backoff via `sleep_fn`; re-raised after cap |
| Candidate touches `protected_paths` | `protected_path_violation=True` | Worktree clean, no commit, Tier 0 skipped |
| Broken/unapplicable diff | `patch_failed=True` → `PATCH_FAILED` | Worktree reset clean, no commit |
| Tier 0 or probe timeout | `timed_out=True` | Subprocess killed, worktree intact/cleaned |

---

## 4. Edge Cases & Boundary Conditions

- Idempotent `init_schema()` invoked twice with identical `embedding_dim` succeeds; conflicting `embedding_dim` raises `SchemaDimensionMismatchError`.
- `checkpoint_step` failure mid-transaction leaves `sessions.spent_tokens`, `cost_ledger`, `search_nodes`, `node_posteriors`, `failure_lessons`, and `session_events` completely unchanged.
- `update_gen_posterior` and `update_cont_posterior` clamp rewards outside `[0, 1]` and never mutate each other's columns.
- `prune_subtree` handles multi-level trees (root → child → grandchild → great-grandchild) without affecting sibling subtrees.
- `BudgetController` in `OVERNIGHT_LOCAL` mode with `max_usd_budget == 0.0` does NOT falsely trip `usd_budget_exhausted` at `$0.00` spend.
- `StagnationCircuitBreaker` does NOT reset stagnation when a lower stage (`syntax_failed` / `patch_failed`) introduces a novel `error_signature` after the session has already reached `tests_failed`.
- `EffortRouter` in `OVERNIGHT_LOCAL` caps concurrency to `<= 2` even if `concurrency.max_concurrency` is configured higher.
- `CodeGitAdapter` leaves zero leftover worktrees (`git worktree list` shows only host repo) and zero dirty files (`git status --porcelain` empty) after clean apply, patch failure, protected violation, timeout, or `run_probe`.
- On Windows, subprocess timeout teardown MUST never hang waiting on `taskkill` or inherited stdout/stderr pipes: always bound `taskkill` and post-kill `communicate()` with short timeouts (<= 2s), fall back to `proc.kill()` + closing pipes, and return `timed_out=True` promptly.

---

## 5. Post-Merge Integration Scenarios

1. **End-to-End Part 1 Flow (Zero-Cost Fakes + Live Postgres + Temp Git Repo)**:
   - Load config via `preset_config("flash_effort_split")`, create a session in `PostgresSearchStore` (`embedding_dim=16`), snapshot a temp git repo with `CodeGitAdapter`, fan out `EffortRouter.build_gen_requests` through `MockModelClient`, apply clean & failing candidate patches, verify deterministically, commit an atomic `StepCheckpoint` with `UsageRecord` + `FailureLesson` (`MockEmbeddingClient`) + `SessionEvent`, observe `BudgetController` and `StagnationCircuitBreaker`, verify `pause_requested` cross-process roundtrip, and release all worktrees cleanly.
2. **Domain Isolation AST Check**:
   - Statically inspect all `.py` files under `smartllm/memory/` and `smartllm/core/` to prove zero imports of `subprocess`, `git`, `docker`, or `pytest`.
3. **Opt-In Live Smoke Test (`tests/test_live_smoke.py`)**:
   - Gated behind `SMARTLLM_LIVE_TESTS=1` (skipped cleanly during normal `$0` pytest runs) validating real cloud/local provider token/`thought_tokens`/`cached_tokens` normalization and a real unified-diff apply + Tier 0 run on a temp git repo.

---

## 6. Acceptance Criteria

- [ ] All stubbed public interfaces implemented without contract workarounds
- [ ] All local gates (`build`, `typecheck`, `lint`, `test`) pass per slice
- [ ] All blind `@tester` Gate 1 (Postgres + `pgvector`), Gate 2 (config/providers/router/budget), Gate 3 (`code_git` temp-repo), and post-merge integration tests pass
- [ ] `tests/test_live_smoke.py` exists, is cleanly gated by `SMARTLLM_LIVE_TESTS=1`, and passes syntax/type/lint checks
- [ ] Strictly read-only `@reviewer` approves all per-slice diffs and post-merge diff
