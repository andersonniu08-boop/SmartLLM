# TASKS: SmartLLM Stage 1 — Part 2 (Slices 4–5)

## Slice DAG

Wave 0 implements AB-MCTS + Tier 0/1/2 verifiers (`slice-4-abmcts-verifiers`) and human-readable telemetry (`slice-5a-telemetry`) in parallel with disjoint `write_allowlist`s. Wave 1 wires them into the resumable `Orchestrator`, headless steering CLI, and dual-regime `BenchmarkHarness` (`slice-5-orchestrator-cli-eval`).

```mermaid
flowchart LR
  s4["slice-4-abmcts-verifiers: AB-MCTS + Tier 0/1/2 Verifiers"] --> s5["slice-5-orchestrator-cli-eval: Orchestrator, Steering CLI & Eval Harness"]
  s5a["slice-5a-telemetry: Live Human-Readable Telemetry"] --> s5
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
    "smartllm/adapters/base.py",
    "smartllm/interface/events.py"
  ],
  "test_allowlist": [
    "tests/test_slice4_abmcts_verifiers.py",
    "tests/test_slice5_telemetry_cli_eval.py",
    "tests/test_integration_part2.py"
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
      "id": "slice-4-abmcts-verifiers",
      "title": "AB-MCTS Backprop & Tier 0/1/2 Verifiers",
      "description": "Implement ABMCTSSelector.backpropagate_path in smartllm/core/ab_mcts.py, Tier0Ranker.deduplicate_by_error_signature in smartllm/verifiers/tier0.py, ProbeVerifier in smartllm/verifiers/tier1_probe.py, and GenRMArbiter grouped tournament in smartllm/verifiers/tier2_genrm.py per SPEC.md Section 2 (Slice 4). Strictly adhere to Domain Isolation (never import subprocess, git, docker, or pytest).",
      "depends_on": [],
      "write_allowlist": [
        "smartllm/core/ab_mcts.py",
        "smartllm/verifiers/tier0.py",
        "smartllm/verifiers/tier1_probe.py",
        "smartllm/verifiers/tier2_genrm.py",
        "smartllm/verifiers/__init__.py"
      ]
    },
    {
      "id": "slice-5a-telemetry",
      "title": "Live Human-Readable Telemetry Renderer",
      "description": "Implement build_telemetry_snapshot and render_telemetry in smartllm/interface/telemetry.py per SPEC.md Section 2 (Slice 5a) and DESIGN.md Section 4.",
      "depends_on": [],
      "write_allowlist": [
        "smartllm/interface/telemetry.py"
      ]
    },
    {
      "id": "slice-5-orchestrator-cli-eval",
      "title": "Resumable Orchestrator, Steering CLI & Dual-Regime Eval Harness",
      "description": "Implement resumable Orchestrator (with Upfront Rubric Gate, AB-MCTS loop, Failure Ledger, atomic checkpointing, pause_requested, StagnationCircuitBreaker, and resume) in smartllm/core/orchestrator.py, full steering CLI (init-db, start, status, pause, prune, hint, resume) in smartllm/interface/cli.py, and dual-regime BenchmarkHarness in smartllm/eval/harness.py per SPEC.md Section 2 (Slice 5). Never import subprocess, git, docker, or pytest inside smartllm/core/.",
      "depends_on": [
        "slice-4-abmcts-verifiers",
        "slice-5a-telemetry"
      ],
      "write_allowlist": [
        "smartllm/core/orchestrator.py",
        "smartllm/eval/harness.py",
        "smartllm/eval/__init__.py",
        "smartllm/interface/cli.py",
        "smartllm/interface/__init__.py"
      ]
    }
  ]
}
```
