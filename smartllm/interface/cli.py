"""Headless steering CLI entrypoint for SmartLLM (Slice 5 stub)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

from smartllm.config import SmartLLMConfig
from smartllm.memory.postgres import PostgresSearchStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smartllm",
        description="SmartLLM — unbounded, resumable test-time compute harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init-db", help="Apply Postgres + pgvector schema migrations.")
    init_p.add_argument("--config", default=None, help="Optional path to smartllm.toml.")
    init_p.add_argument("--preset", default="flash_effort_split", help="Preset config name.")
    init_p.add_argument("--embedding-dim", type=int, default=None, help="Vector dim override.")

    start_p = sub.add_parser("start", help="Start a resumable search session.")
    start_p.add_argument("--config", default=None, help="Path to smartllm.toml.")
    start_p.add_argument("--preset", default="flash_effort_split", help="Built-in preset name.")
    start_p.add_argument("--repo", required=True, help="Path to target git repository.")
    start_p.add_argument("--prompt", required=True, help="Task specification prompt.")
    start_p.add_argument("--task-id", default="ad-hoc", help="Task identifier.")
    start_p.add_argument("--verify-cmd", action="append", default=[], help="Tier 0 verify command.")
    start_p.add_argument("--protect", action="append", default=[], help="Protected path glob.")
    start_p.add_argument("--max-budget", type=float, default=None, help="Hard USD budget override.")
    start_p.add_argument("--max-minutes", type=float, default=None, help="Hard wall-clock cap.")
    start_p.add_argument("--events-out", default=None, help="Optional JSONL event log output path.")
    start_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    status_p = sub.add_parser("status", help="Inspect session telemetry.")
    status_p.add_argument("session_id", help="Session UUID.")
    status_p.add_argument("--config", default=None)
    status_p.add_argument("--json", action="store_true")

    pause_p = sub.add_parser("pause", help="Signal graceful pause for a running session.")
    pause_p.add_argument("session_id", help="Session UUID.")
    pause_p.add_argument("--config", default=None)

    prune_p = sub.add_parser("prune", help="Prune a node and its descendants.")
    prune_p.add_argument("session_id", help="Session UUID.")
    prune_p.add_argument("node_id", help="Node UUID.")
    prune_p.add_argument("--config", default=None)

    hint_p = sub.add_parser("hint", help="Inject steering guidance into a session.")
    hint_p.add_argument("session_id", help="Session UUID.")
    hint_p.add_argument("guidance", help="Steering guidance text.")
    hint_p.add_argument("--node-id", default=None, help="Optional node UUID scope.")
    hint_p.add_argument("--config", default=None)

    resume_p = sub.add_parser("resume", help="Resume a paused session.")
    resume_p.add_argument("session_id", help="Session UUID.")
    resume_p.add_argument("--config", default=None)
    resume_p.add_argument("--preset", default="flash_effort_split")
    resume_p.add_argument("--add-budget", type=float, default=0.0)
    resume_p.add_argument("--add-minutes", type=float, default=0.0)
    resume_p.add_argument("--add-tokens", type=int, default=0)
    resume_p.add_argument("--add-iterations", type=int, default=0)
    resume_p.add_argument("--widen", action="store_true")
    resume_p.add_argument("--escalate", action="store_true")
    resume_p.add_argument("--events-out", default=None)
    resume_p.add_argument("--json", action="store_true")

    return parser


async def run_cli_async(
    argv: Sequence[str] | None = None,
    *,
    store_factory: Callable[[SmartLLMConfig], PostgresSearchStore] | None = None,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> int:
    """Async CLI execution entrypoint supporting dependency injection for tests (Slice 5 stub)."""
    raise NotImplementedError("Slice 5: implement CLI command handlers.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    print(f"Command '{args.command}' is stubbed for Slice 5.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
