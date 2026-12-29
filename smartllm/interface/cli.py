"""Headless CLI entrypoint for SmartLLM (Stage 1)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from smartllm.config import SmartLLMConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smartllm",
        description="SmartLLM — externalized test-time compute harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Apply Postgres + pgvector schema migrations.")

    run_p = sub.add_parser("run", help="Run anytime AB-MCTS search on a code_git task.")
    run_p.add_argument("--repo", required=True, help="Path to target git repository.")
    run_p.add_argument("--prompt", required=True, help="Task specification prompt.")
    run_p.add_argument("--task-id", default="ad-hoc", help="Identifier for the task.")
    run_p.add_argument(
        "--verify-cmd",
        action="append",
        default=[],
        help="Deterministic Tier 0 command (repeatable).",
    )
    run_p.add_argument(
        "--protect",
        action="append",
        default=[],
        help="Read-only evaluation path pattern protected from candidate edits (repeatable).",
    )
    run_p.add_argument("--events-out", default=None, help="Optional JSONL event log output path.")

    inspect_p = sub.add_parser("inspect", help="Inspect a completed or active search run.")
    inspect_p.add_argument("run_id", help="UUID of the search run.")

    sub.add_parser("config", help="Print resolved SmartLLM configuration.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = SmartLLMConfig.from_env()

    if args.command == "config":
        print(f"database_url={config.database_url}")
        print(f"default_model={config.provider.default_model}")
        print(f"compressor_model={config.provider.compressor_model}")
        print(f"embedding_model={config.provider.embedding_model} ({config.provider.embedding_dim}d)")
        print(f"max_concurrency={config.concurrency.max_concurrency}")
        print(
            f"budget=tokens:{config.budget.max_total_tokens}, "
            f"usd:${config.budget.max_usd_budget:.2f}, "
            f"wall:{config.budget.max_wall_clock_seconds:.0f}s"
        )
        return 0

    print(
        f"Command '{args.command}' is scaffolded and awaiting Slice 1–5 implementation.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
