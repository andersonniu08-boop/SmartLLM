-- SmartLLM Stage 1 Schema (PostgreSQL 17 + pgvector)
-- Externalized search tree, separated GEN/CONT Beta posteriors,
-- normalized failure ledger with HNSW vector index, and cost/event logs.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Top-level search runs
CREATE TABLE IF NOT EXISTS search_runs (
    run_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id           TEXT NOT NULL,
    domain            TEXT NOT NULL,
    task_spec_json    JSONB NOT NULL,
    difficulty_tier   TEXT CHECK (difficulty_tier IN ('easy', 'medium', 'hard')),
    status            TEXT NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running', 'solved', 'exhausted', 'stagnated', 'failed', 'cancelled')),
    stop_reason       TEXT,
    best_node_id      UUID,
    max_total_tokens  BIGINT NOT NULL,
    max_usd_budget    NUMERIC(12, 6) NOT NULL,
    max_wall_clock_s  DOUBLE PRECISION NOT NULL,
    spent_tokens      BIGINT NOT NULL DEFAULT 0,
    spent_thought_tok BIGINT NOT NULL DEFAULT 0,
    spent_usd         NUMERIC(12, 6) NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Immutable search tree nodes (state snapshots)
CREATE TABLE IF NOT EXISTS search_nodes (
    node_id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id            UUID NOT NULL REFERENCES search_runs(run_id) ON DELETE CASCADE,
    parent_id         UUID REFERENCES search_nodes(node_id) ON DELETE CASCADE,
    depth             INTEGER NOT NULL DEFAULT 0,
    state_ref         TEXT NOT NULL,                 -- e.g. git commit SHA
    state_meta_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    hypothesis        TEXT NOT NULL DEFAULT '',
    strategy_tag      TEXT NOT NULL DEFAULT 'root',  -- minimal_fix, structural_refactor, cont_refine, etc.
    action_origin     TEXT NOT NULL DEFAULT 'root'
                      CHECK (action_origin IN ('root', 'gen', 'cont', 'escalate')),
    status            TEXT NOT NULL DEFAULT 'open'
                      CHECK (status IN ('open', 'verified', 'pruned', 'dead_end')),
    visit_count       INTEGER NOT NULL DEFAULT 0,
    stagnation_count  INTEGER NOT NULL DEFAULT 0,
    distilled_summary TEXT NOT NULL DEFAULT '',
    diff_stat         TEXT NOT NULL DEFAULT '',
    grounding_json    JSONB,
    critic_score      DOUBLE PRECISION,
    tokens_spent      BIGINT NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_search_nodes_run_parent
    ON search_nodes (run_id, parent_id);
CREATE INDEX IF NOT EXISTS idx_search_nodes_run_status
    ON search_nodes (run_id, status);

-- 3. Separated GEN vs CONT Bayesian posteriors per node (AB-MCTS)
CREATE TABLE IF NOT EXISTS node_posteriors (
    node_id           UUID PRIMARY KEY REFERENCES search_nodes(node_id) ON DELETE CASCADE,
    -- Virtual GEN action posterior: quality of spawning new siblings from this node
    gen_alpha         DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (gen_alpha > 0),
    gen_beta          DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (gen_beta > 0),
    gen_pulls         INTEGER NOT NULL DEFAULT 0,
    -- Concrete CONT action posterior: quality of refining this node further
    cont_alpha        DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (cont_alpha > 0),
    cont_beta         DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (cont_beta > 0),
    cont_pulls        INTEGER NOT NULL DEFAULT 0,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Dead-end / Failure Ledger (normalized lessons, never raw logs)
CREATE TABLE IF NOT EXISTS failure_lessons (
    lesson_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id            UUID NOT NULL REFERENCES search_runs(run_id) ON DELETE CASCADE,
    node_id           UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    domain            TEXT NOT NULL,
    hypothesis        TEXT NOT NULL,
    error_signature   TEXT NOT NULL,                 -- normalized hash/fingerprint
    root_cause_lesson TEXT NOT NULL,
    embedding_model   TEXT NOT NULL,
    embedding         vector(1536) NOT NULL,         -- L2-normalized 1536-d vector
    hit_count         INTEGER NOT NULL DEFAULT 1,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, error_signature)
);

CREATE INDEX IF NOT EXISTS idx_failure_lessons_run_domain
    ON failure_lessons (run_id, domain);
CREATE INDEX IF NOT EXISTS idx_failure_lessons_embedding_hnsw
    ON failure_lessons USING hnsw (embedding vector_cosine_ops);

-- 5. Fine-grained LLM cost & token accounting ledger (includes hidden thought tokens)
CREATE TABLE IF NOT EXISTS cost_ledger (
    entry_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id            UUID NOT NULL REFERENCES search_runs(run_id) ON DELETE CASCADE,
    node_id           UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    role              TEXT NOT NULL,
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    effort_level      TEXT NOT NULL,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    thought_tokens    INTEGER NOT NULL DEFAULT 0,
    cached_tokens     INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    usd_cost          NUMERIC(12, 6) NOT NULL DEFAULT 0,
    latency_ms        INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cost_ledger_run
    ON cost_ledger (run_id, created_at);

-- 6. Structured append-only event stream (CLI stream now; Stage 2 MCP/UI feed later)
CREATE TABLE IF NOT EXISTS run_events (
    seq_id            BIGSERIAL PRIMARY KEY,
    run_id            UUID NOT NULL REFERENCES search_runs(run_id) ON DELETE CASCADE,
    node_id           UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    event_type        TEXT NOT NULL,
    payload_json      JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_run_events_run_seq
    ON run_events (run_id, seq_id);
