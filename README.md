# SmartLLM

Externalized test-time compute harness that turns a fast base model (Flash-class, toggled between `low` and `high` reasoning effort) into an anytime search, verification, and memory engine.

See [`DESIGN.md`](./DESIGN.md) for the full v0.2 system architecture, research foundations, and Stage 1 locked decisions.

## Stage 1 Stack

- **Domain Adapter:** `code_git` (isolated `git worktree` sandboxes + protected evaluation test paths)
- **Persistence:** PostgreSQL 17 + `pgvector` (`migrations/001_initial_schema.sql`)
- **Provider:** Provider-agnostic `ModelClient` / `EmbeddingClient` Protocols, Google Gemini (`google-genai >= 3.8.0`, Interactions API + `gemini-embedding-001`) first
- **Interface:** Headless CLI + structured JSONL/DB event stream (MCP & live tree UI in Stage 2)

## Quick Local Setup

1. **Start PostgreSQL + `pgvector`:**

   ```bash
   docker compose up -d
   ```

2. **Create a virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

3. **Configure environment variables:**

   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY and SMARTLLM_DATABASE_URL
   ```

4. **Run scaffold smoke tests:**

   ```bash
   python -m unittest discover -s tests
   ```

## Repository Layout

```text
smartllm/
├── DESIGN.md                         # v0.2 architecture & locked Stage 1 decisions
├── docker-compose.yml                # Local Postgres 17 + pgvector
├── migrations/
│   └── 001_initial_schema.sql        # Search tree, GEN/CONT posteriors, failure ledger, cost/event logs
├── smartllm/
│   ├── config.py                     # Runtime, budget, concurrency, and provider settings
│   ├── types.py                      # Core domain-agnostic data contracts
│   ├── providers/                    # ModelClient/EmbeddingClient Protocols + Gemini Interactions adapter
│   ├── core/                         # AB-MCTS selector, effort router, budget ledger, orchestrator
│   ├── memory/                       # SearchStore/FailureLedger Protocols + Postgres/pgvector implementation
│   ├── adapters/                     # DomainAdapter Protocol + Stage 1 code_git adapter
│   ├── verifiers/                    # Tier 0 graded checks, Tier 1 active probes, Tier 2 GenRM tournament
│   ├── eval/                         # Budget-matched benchmark harness (Oracle Pass@Tree vs Selected Pass@1)
│   └── interface/                    # Structured event sinks + headless CLI
└── tests/
    └── test_scaffold.py              # Contract and smoke tests
```
