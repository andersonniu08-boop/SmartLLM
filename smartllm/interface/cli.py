"""Headless steering CLI entrypoint for SmartLLM."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict
from typing import Any, cast
from uuid import UUID

from smartllm.adapters.code_git import CodeGitAdapter
from smartllm.config import PresetName, SmartLLMConfig, load_config, preset_config
from smartllm.core.orchestrator import Orchestrator
from smartllm.core.router import EffortRouter
from smartllm.interface.events import CompositeEventSink, EventSink, JsonlEventSink
from smartllm.interface.telemetry import (
    TelemetrySnapshot,
    build_telemetry_snapshot,
    render_telemetry,
)
from smartllm.memory.models import NodeNotFoundError, SessionNotFoundError
from smartllm.memory.postgres import PostgresSearchStore
from smartllm.memory.store import FailureLedger, SearchStore
from smartllm.providers.base import EmbeddingClient, ModelClient
from smartllm.providers.embeddings import (
    GoogleGenAIEmbeddingClient,
    OpenAICompatEmbeddingClient,
)
from smartllm.providers.google_genai import GoogleGenAIModelClient
from smartllm.providers.openai_compat import OpenAICompatModelClient
from smartllm.types import RoleSlot, RunResult, TaskSpec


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
    status_p.add_argument("--preset", default="flash_effort_split")
    status_p.add_argument("--json", action="store_true")

    pause_p = sub.add_parser("pause", help="Signal graceful pause for a running session.")
    pause_p.add_argument("session_id", help="Session UUID.")
    pause_p.add_argument("--config", default=None)
    pause_p.add_argument("--preset", default="flash_effort_split")

    prune_p = sub.add_parser("prune", help="Prune a node and its descendants.")
    prune_p.add_argument("session_id", help="Session UUID.")
    prune_p.add_argument("node_id", help="Node UUID.")
    prune_p.add_argument("--config", default=None)
    prune_p.add_argument("--preset", default="flash_effort_split")

    hint_p = sub.add_parser("hint", help="Inject steering guidance into a session.")
    hint_p.add_argument("session_id", help="Session UUID.")
    hint_p.add_argument("guidance", help="Steering guidance text.")
    hint_p.add_argument("--node-id", default=None, help="Optional node UUID scope.")
    hint_p.add_argument("--config", default=None)
    hint_p.add_argument("--preset", default="flash_effort_split")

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


def _load_effective_config(args: argparse.Namespace) -> SmartLLMConfig:
    config_path = getattr(args, "config", None)
    if config_path:
        cfg = load_config(config_path)
    else:
        preset_name = cast(PresetName, getattr(args, "preset", "flash_effort_split"))
        cfg = preset_config(preset_name)
    env_db = os.environ.get("SMARTLLM_DATABASE_URL")
    if env_db and not config_path:
        cfg = cfg.model_copy(update={"database_url": env_db})
    return cfg


def _parse_uuid_arg(raw: str, label: str) -> UUID | None:
    try:
        return UUID(raw)
    except ValueError:
        print(f"Invalid {label} UUID: {raw!r}", file=sys.stderr)
        return None


def _build_event_sink(cfg: SmartLLMConfig, events_out: str | None) -> EventSink | None:
    sinks: list[EventSink] = []
    if events_out:
        sinks.append(JsonlEventSink(events_out))
    if cfg.event_log_path and cfg.event_log_path != events_out:
        sinks.append(JsonlEventSink(cfg.event_log_path))
    if not sinks:
        return None
    if len(sinks) == 1:
        return sinks[0]
    return CompositeEventSink(sinks)


def _build_model_clients(cfg: SmartLLMConfig) -> dict[RoleSlot, ModelClient]:
    clients: dict[RoleSlot, ModelClient] = {}
    for slot in RoleSlot:
        role_cfg = cfg.models.for_slot(slot)
        api_key = os.environ.get(role_cfg.api_key_env) if role_cfg.api_key_env else None
        pricing_map = {role_cfg.model: role_cfg.pricing.to_model_pricing()}
        if role_cfg.provider == "google_genai":
            clients[slot] = GoogleGenAIModelClient(
                api_key=api_key,
                pricing_by_model=pricing_map,
            )
        else:
            clients[slot] = OpenAICompatModelClient(
                base_url=role_cfg.base_url,
                api_key=api_key,
                pricing_by_model=pricing_map,
                supports_temperature_with_thinking=role_cfg.supports_temperature_with_thinking,
            )
    return clients


def _build_embedding_client(cfg: SmartLLMConfig) -> EmbeddingClient:
    emb_cfg = cfg.embeddings
    api_key = os.environ.get(emb_cfg.api_key_env) if emb_cfg.api_key_env else None
    if emb_cfg.provider == "google_genai":
        return GoogleGenAIEmbeddingClient(
            model=emb_cfg.model,
            dimensions=emb_cfg.dimensions,
            api_key=api_key,
        )
    return OpenAICompatEmbeddingClient(
        model=emb_cfg.model,
        dimensions=emb_cfg.dimensions,
        base_url=emb_cfg.base_url,
        api_key=api_key,
    )


def _default_orchestrator_factory(
    cfg: SmartLLMConfig,
    store: SearchStore,
    event_sink: EventSink | None = None,
) -> Orchestrator:
    clients = _build_model_clients(cfg)
    embeddings = _build_embedding_client(cfg)
    router = EffortRouter(cfg, clients)
    adapter = CodeGitAdapter(worktree_root=cfg.worktree_root)
    return Orchestrator(
        config=cfg,
        store=store,
        failure_ledger=cast(FailureLedger, store),
        adapter=adapter,
        router=router,
        embeddings=embeddings,
        event_sink=event_sink,
    )


async def _instantiate_orchestrator(
    orchestrator_factory: Callable[..., Any] | None,
    cfg: SmartLLMConfig,
    store: Any,
    event_sink: EventSink | None,
) -> Any:
    if orchestrator_factory is None:
        return _default_orchestrator_factory(cfg, store, event_sink=event_sink)

    sig = inspect.signature(orchestrator_factory)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "event_sink" in params or accepts_var_kw:
        orch = orchestrator_factory(cfg, store, event_sink=event_sink)
    elif len(params) >= 3:
        orch = orchestrator_factory(cfg, store, event_sink)
    else:
        orch = orchestrator_factory(cfg, store)
    if inspect.isawaitable(orch):
        orch = await orch
    return orch


async def _open_store(
    stack: AsyncExitStack,
    store: Any,
) -> Any:
    if hasattr(store, "__aenter__") and hasattr(store, "__aexit__"):
        return await stack.enter_async_context(store)
    close_fn = getattr(store, "close", None)
    if callable(close_fn):

        async def _close() -> None:
            res = close_fn()
            if inspect.isawaitable(res):
                await res

        stack.push_async_callback(_close)
    return store


async def _render_run_output(
    store: Any,
    result: RunResult,
    *,
    as_json: bool,
) -> None:
    session = await store.get_session(result.session_id)
    if session is not None:
        nodes = await store.list_session_nodes(result.session_id)
        snapshot: TelemetrySnapshot = build_telemetry_snapshot(session, nodes)
        if as_json:
            payload = asdict(snapshot)
            payload["solved"] = result.solved
            payload["oracle_solved"] = result.oracle_solved
            payload["stop_reason"] = result.stop_reason
            print(json.dumps(payload, indent=2))
        else:
            print(render_telemetry(snapshot))
        return

    fallback_payload = {
        "session_id": str(result.session_id),
        "task_id": result.task_id,
        "solved": result.solved,
        "oracle_solved": result.oracle_solved,
        "stop_reason": result.stop_reason,
        "total_nodes": result.total_nodes,
        "total_tokens": result.total_tokens,
        "thought_tokens": result.thought_tokens,
        "total_usd": result.total_usd,
        "active_compute_seconds": result.active_compute_seconds,
    }
    if as_json:
        print(json.dumps(fallback_payload, indent=2))
    else:
        print(
            f"Session: {result.session_id} | solved={result.solved} | "
            f"oracle_solved={result.oracle_solved} | stop_reason={result.stop_reason}"
        )


async def run_cli_async(
    argv: Sequence[str] | None = None,
    *,
    store_factory: Callable[[SmartLLMConfig], Any] | None = None,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> int:
    """Async CLI execution entrypoint supporting dependency injection for tests."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _load_effective_config(args)

    if args.command == "start":
        updates: dict[str, Any] = {}
        if args.max_budget is not None:
            updates["max_usd_budget"] = args.max_budget
        if args.max_minutes is not None:
            updates["max_wall_clock_minutes"] = args.max_minutes
        if updates:
            cfg = cfg.model_copy(update={"session": cfg.session.model_copy(update=updates)})

    make_store = store_factory or (
        lambda c: PostgresSearchStore(c.database_url, embedding_dim=c.embeddings.dimensions)
    )

    async with AsyncExitStack() as stack:
        store = await _open_store(stack, make_store(cfg))

        if args.command == "init-db":
            dim = args.embedding_dim or cfg.embeddings.dimensions
            await store.init_schema(embedding_dim=dim)
            print(f"Initialized SmartLLM database schema (vector({dim})).")
            return 0

        if args.command == "start":
            task = TaskSpec(
                task_id=args.task_id,
                domain="code_git",
                prompt=args.prompt,
                repo_path=args.repo,
                verify_commands=tuple(args.verify_cmd),
                protected_paths=tuple(args.protect),
            )
            event_sink = _build_event_sink(cfg, args.events_out)
            orchestrator = await _instantiate_orchestrator(
                orchestrator_factory,
                cfg,
                store,
                event_sink,
            )
            result = await orchestrator.run(task)
            await _render_run_output(store, result, as_json=args.json)
            return 0

        if args.command == "status":
            sid = _parse_uuid_arg(args.session_id, "session_id")
            if sid is None:
                return 1
            session = await store.get_session(sid)
            if session is None:
                print(f"Session not found: {sid}", file=sys.stderr)
                return 1
            nodes = await store.list_session_nodes(sid)
            snapshot = build_telemetry_snapshot(session, nodes)
            if args.json:
                print(json.dumps(asdict(snapshot), indent=2))
            else:
                print(render_telemetry(snapshot))
            return 0

        if args.command == "pause":
            sid = _parse_uuid_arg(args.session_id, "session_id")
            if sid is None:
                return 1
            try:
                await store.set_pause_requested(sid, True)
            except SessionNotFoundError:
                print(f"Session not found: {sid}", file=sys.stderr)
                return 1
            print(f"Pause requested for session {sid}.")
            return 0

        if args.command == "prune":
            sid = _parse_uuid_arg(args.session_id, "session_id")
            nid = _parse_uuid_arg(args.node_id, "node_id")
            if sid is None or nid is None:
                return 1
            session = await store.get_session(sid)
            if session is None:
                print(f"Session not found: {sid}", file=sys.stderr)
                return 1
            node = await store.get_node(nid)
            if node is None or node.session_id != sid:
                print(f"Node {nid} not found in session {sid}.", file=sys.stderr)
                return 1
            try:
                pruned_ids = await store.prune_subtree(nid)
            except NodeNotFoundError:
                print(f"Node not found: {nid}", file=sys.stderr)
                return 1
            print(f"Pruned {len(pruned_ids)} node(s) in session {sid}.")
            return 0

        if args.command == "hint":
            sid = _parse_uuid_arg(args.session_id, "session_id")
            if sid is None:
                return 1
            hint_node_id: UUID | None = None
            if args.node_id is not None:
                hint_node_id = _parse_uuid_arg(args.node_id, "node_id")
                if hint_node_id is None:
                    return 1
            try:
                hint = await store.add_hint(sid, args.guidance, node_id=hint_node_id)
            except SessionNotFoundError:
                print(f"Session not found: {sid}", file=sys.stderr)
                return 1
            except NodeNotFoundError:
                print(f"Node not found: {hint_node_id}", file=sys.stderr)
                return 1
            print(f"Added hint {hint.hint_id} to session {sid}.")
            return 0

        if args.command == "resume":
            sid = _parse_uuid_arg(args.session_id, "session_id")
            if sid is None:
                return 1
            event_sink = _build_event_sink(cfg, args.events_out)
            orchestrator = await _instantiate_orchestrator(
                orchestrator_factory,
                cfg,
                store,
                event_sink,
            )
            try:
                result = await orchestrator.resume(
                    sid,
                    add_usd=args.add_budget,
                    add_minutes=args.add_minutes,
                    add_tokens=args.add_tokens,
                    add_iterations=args.add_iterations,
                    widen=args.widen,
                    escalate=args.escalate,
                )
            except SessionNotFoundError:
                print(f"Session not found: {sid}", file=sys.stderr)
                return 1
            await _render_run_output(store, result, as_json=args.json)
            return 0

    print(f"Unsupported command: {args.command}", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    # Parse args before entering asyncio.run so --help / arg errors work
    # even when main() is invoked from an active event loop.
    build_parser().parse_args(argv)
    if sys.platform == "win32":
        return asyncio.run(
            run_cli_async(argv),
            loop_factory=asyncio.SelectorEventLoop,
        )
    return asyncio.run(run_cli_async(argv))


if __name__ == "__main__":
    raise SystemExit(main())
