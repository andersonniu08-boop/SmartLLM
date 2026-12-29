-- SmartLLM Stage 1 Schema (PostgreSQL 17 + pgvector)
-- Parameterized-dimension idempotent migration for resumable sessions,
-- externalized search tree, separated GEN/CONT Beta posteriors,
-- normalized failure ledger with HNSW vector index, hints, and cost/event logs.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 0. Schema metadata (persists configured vector dimension)
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 1. Persistent, resumable SmartLLM sessions
CREATE TABLE IF NOT EXISTS sessions (
    session_id             UUID PRIMARY KEY,
    task_id                TEXT NOT NULL,
    domain                 TEXT NOT NULL,
    task_spec_json         JSONB NOT NULL,
    rubric_json            JSONB NOT NULL DEFAULT '[]'::jsonb,
    mode                   TEXT NOT NULL CHECK (mode IN ('metered_api', 'overnight_local')),
    difficulty_tier        TEXT CHECK (difficulty_tier IN ('easy', 'medium', 'hard')),
    status                 TEXT NOT NULL
                           CHECK (status IN (
                               'running',
                               'paused_user',
                               'paused_stagnation',
                               'paused_budget',
                               'solved',
                               'stopped',
                               'failed'
                           )),
    pause_requested        BOOLEAN NOT NULL DEFAULT FALSE,
    stop_reason            TEXT,
    best_node_id           UUID,
    max_usd_budget         DOUBLE PRECISION NOT NULL,
    max_total_tokens       BIGINT NOT NULL,
    max_wall_clock_minutes DOUBLE PRECISION NOT NULL,
    max_iterations         INTEGER NOT NULL,
    stagnation_window_k    INTEGER NOT NULL,
    spent_tokens           BIGINT NOT NULL DEFAULT 0,
    spent_thought_tokens   BIGINT NOT NULL DEFAULT 0,
    spent_usd              DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    active_compute_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    iterations_completed   INTEGER NOT NULL DEFAULT 0,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_status
    ON sessions (status, updated_at);

-- 2. Immutable search tree nodes (externalized state snapshots)
CREATE TABLE IF NOT EXISTS search_nodes (
    node_id           UUID PRIMARY KEY,
    session_id        UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    parent_id         UUID REFERENCES search_nodes(node_id) ON DELETE CASCADE,
    depth             INTEGER NOT NULL DEFAULT 0,
    state_ref         TEXT NOT NULL,
    state_meta_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    hypothesis        TEXT NOT NULL DEFAULT '',
    strategy_tag      TEXT NOT NULL DEFAULT 'root',
    action_origin     TEXT NOT NULL DEFAULT 'root'
                      CHECK (action_origin IN ('root', 'gen', 'cont', 'escalate')),
    status            TEXT NOT NULL DEFAULT 'open'
                      CHECK (status IN ('open', 'verified', 'pruned', 'dead_end')),
    visit_count       INTEGER NOT NULL DEFAULT 0,
    stagnation_count  INTEGER NOT NULL DEFAULT 0,
    distilled_summary TEXT NOT NULL DEFAULT '',
    diff_stat_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
    grounding_json    JSONB,
    critic_score      DOUBLE PRECISION,
    tokens_spent      BIGINT NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_search_nodes_session_parent
    ON search_nodes (session_id, parent_id);
CREATE INDEX IF NOT EXISTS idx_search_nodes_session_status
    ON search_nodes (session_id, status);

-- 3. Separated GEN vs CONT Bayesian posteriors per node (AB-MCTS)
CREATE TABLE IF NOT EXISTS node_posteriors (
    node_id    UUID PRIMARY KEY REFERENCES search_nodes(node_id) ON DELETE CASCADE,
    gen_alpha  DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (gen_alpha > 0),
    gen_beta   DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (gen_beta > 0),
    gen_pulls  INTEGER NOT NULL DEFAULT 0,
    cont_alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (cont_alpha > 0),
    cont_beta  DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (cont_beta > 0),
    cont_pulls INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Dead-end / Failure Ledger (normalized lessons with HNSW cosine vector index)
CREATE TABLE IF NOT EXISTS failure_lessons (
    lesson_id         UUID PRIMARY KEY,
    session_id        UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    domain            TEXT NOT NULL,
    hypothesis        TEXT NOT NULL,
    error_signature   TEXT NOT NULL,
    root_cause_lesson TEXT NOT NULL,
    embedding_model   TEXT NOT NULL,
    embedding         vector({{EMBEDDING_DIM}}) NOT NULL,
    occurrence_count  INTEGER NOT NULL DEFAULT 1,
    node_ids          UUID[] NOT NULL DEFAULT '{}'::uuid[],
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, error_signature)
);

CREATE INDEX IF NOT EXISTS idx_failure_lessons_session_domain
    ON failure_lessons (session_id, domain);
CREATE INDEX IF NOT EXISTS idx_failure_lessons_embedding_hnsw
    ON failure_lessons USING hnsw (embedding vector_cosine_ops);

-- 5. Timestamped human steering hints
CREATE TABLE IF NOT EXISTS session_hints (
    hint_id    UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    node_id    UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    guidance   TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_session_hints_session_created
    ON session_hints (session_id, created_at);

-- 6. Fine-grained LLM cost & token accounting ledger (includes hidden thought tokens)
CREATE TABLE IF NOT EXISTS cost_ledger (
    entry_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id     UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    node_id        UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    role_slot      TEXT NOT NULL,
    role           TEXT NOT NULL,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    effort_level   TEXT,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    thought_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens  INTEGER NOT NULL DEFAULT 0,
    total_tokens   INTEGER NOT NULL DEFAULT 0,
    usd_cost       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms     INTEGER NOT NULL DEFAULT 0,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cost_ledger_session_created
    ON cost_ledger (session_id, created_at);

-- 7. Structured append-only event stream
CREATE TABLE IF NOT EXISTS session_events (
    seq_id       BIGSERIAL PRIMARY KEY,
    session_id   UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    node_id      UUID REFERENCES search_nodes(node_id) ON DELETE SET NULL,
    event_type   TEXT NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_session_events_session_seq
    ON session_events (session_id, seq_id);
