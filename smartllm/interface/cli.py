"""Headless CLI entrypoint for SmartLLM (Part 2 / Slice 5 stub)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smartllm",
        description="SmartLLM — unbounded, resumable test-time compute harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="Apply Postgres + pgvector schema migrations.")

    start_p = sub.add_parser("start", help="Start a resumable search session.")
    start_p.add_argument("--config", required=False, help="Path to smartllm.toml.")
    start_p.add_argument("--repo", required=True, help="Path to target git repository.")
    start_p.add_argument("--prompt", required=True, help="Task specification prompt.")

    status_p = sub.add_parser("status", help="Inspect session telemetry.")
    status_p.add_argument("session_id", help="Session UUID.")

    pause_p = sub.add_parser("pause", help="Signal graceful pause for a running session.")
    pause_p.add_argument("session_id", help="Session UUID.")

    prune_p = sub.add_parser("prune", help="Prune a node and its descendants.")
    prune_p.add_argument("session_id", help="Session UUID.")
    prune_p.add_argument("node_id", help="Node UUID.")

    hint_p = sub.add_parser("hint", help="Inject steering guidance into a session.")
    hint_p.add_argument("session_id", help="Session UUID.")
    hint_p.add_argument("guidance", help="Steering guidance text.")

    resume_p = sub.add_parser("resume", help="Resume a paused session.")
    resume_p.add_argument("session_id", help="Session UUID.")
    resume_p.add_argument("--add-budget", type=float, default=0.0)
    resume_p.add_argument("--add-minutes", type=float, default=0.0)
    resume_p.add_argument("--escalate", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    print(
        f"Command '{args.command}' is stubbed for Part 2 (Slice 5).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
