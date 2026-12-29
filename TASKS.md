# TASKS: SmartLLM Stage 1 — Part 1 (Slices 1–3)

## Slice DAG

All three slices depend only on the frozen `public_interfaces` committed in the architect baseline and have completely disjoint `write_allowlist`s, allowing parallel implementation in isolated git worktrees followed by blind integration testing and read-only review.

```mermaid
flowchart LR
  baseline["Architect Baseline (SPEC.md + public_interfaces)"] --> s1["slice-1-storage: Postgres + pgvector Sessions & Memory"]
  baseline --> s2["slice-2-providers-router-budget: Config, Providers, Router & Budget"]
  baseline --> s3["slice-3-code-git: code_git Worktree Adapter"]
```

## Machine-Readable Manifest

```json tasks-manifest
{
  "spec_path": "SPEC.md",
  "public_interfaces": [
    "smartllm/types.py",
    "smartllm/memory/models.py",
    "smartllm/memory/store.py",
    "smartllm/providers/base.py",
    "smartllm/adapters/base.py"
  ],
  "test_allowlist": [
    "tests/test_slice1_storage.py",
    "tests/test_slice2_providers_router_budget.py",
    "tests/test_slice3_code_git.py",
    "tests/test_integration_part1.py",
    "tests/test_live_smoke.py"
  ],
  "gates": {
    "build": "C:/Users/ander/.gemini/antigravity/scratch/smartllm/.venv/Scripts/python.exe -m compileall -q smartllm tests",
    "typecheck": "C:/Users/ander/.gemini/antigravity/scratch/smartllm/.venv/Scripts/python.exe -m mypy smartllm tests",
    "lint": "C:/Users/ander/.gemini/antigravity/scratch/smartllm/.venv/Scripts/python.exe -m ruff check smartllm tests",
    "test": "C:/Users/ander/.gemini/antigravity/scratch/smartllm/.venv/Scripts/python.exe -m pytest -q"
  },
  "post_merge_test_command": "C:/Users/ander/.gemini/antigravity/scratch/smartllm/.venv/Scripts/python.exe -m pytest -v",
  "max_fix_loops": 2,
  "slices": [
    {
      "id": "slice-1-storage",
      "title": "Sessions, Postgres + pgvector Schema & Store",
      "description": "Implement idempotent parameterized-dimension SQL migration in migrations/001_initial_schema.sql and async psycopg_pool + pgvector PostgresSearchStore in smartllm/memory/postgres.py per SPEC.md Section 2 (Slice 1). Strictly adhere to Domain Isolation (never import subprocess, git, docker, or pytest).",
      "depends_on": [],
      "write_allowlist": [
        "migrations/001_initial_schema.sql",
        "smartllm/memory/postgres.py",
        "smartllm/memory/__init__.py"
      ]
    },
    {
      "id": "slice-2-providers-router-budget",
      "title": "Unified Role Config, Providers, Router & Budget",
      "description": "Implement Pydantic v2 smartllm.toml loader & presets in smartllm/config.py, stateless OpenAICompatModelClient, GoogleGenAIModelClient, and EmbeddingClients in smartllm/providers/, dual-mode EffortRouter in smartllm/core/router.py, and BudgetController + StagnationCircuitBreaker in smartllm/core/budget.py per SPEC.md Section 2 (Slice 2). Strictly adhere to Domain Isolation (never import subprocess, git, docker, or pytest).",
      "depends_on": [],
      "write_allowlist": [
        "smartllm/config.py",
        "smartllm/providers/openai_compat.py",
        "smartllm/providers/google_genai.py",
        "smartllm/providers/embeddings.py",
        "smartllm/providers/__init__.py",
        "smartllm/core/router.py",
        "smartllm/core/budget.py",
        "smartllm/core/__init__.py"
      ]
    },
    {
      "id": "slice-3-code-git",
      "title": "code_git Domain Adapter with Worktree Isolation",
      "description": "Implement CodeGitAdapter in smartllm/adapters/code_git.py per SPEC.md Section 2 (Slice 3): detached refs/smartllm/<session_key>/<node_key> snapshots, isolated git worktree creation/teardown in try/finally, unified diff & structured edit-block parsing, protected_paths pre-apply glob & pre-verify SHA256 enforcement, graded Tier 0 verification with timeouts and error_signature normalization, isolated run_probe execution, and render_for_critic.",
      "depends_on": [],
      "write_allowlist": [
        "smartllm/adapters/code_git.py",
        "smartllm/adapters/__init__.py"
      ]
    }
  ]
}
```
