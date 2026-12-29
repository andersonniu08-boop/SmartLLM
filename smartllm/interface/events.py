"""Structured event sinks for CLI telemetry and Stage 2 MCP/UI consumers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from smartllm.types import RunEvent


class EventSink(Protocol):
    """Receives append-only RunEvent records during search execution."""

    async def emit(self, event: RunEvent) -> None: ...


class JsonlEventSink:
    """Appends structured RunEvent lines to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    async def emit(self, event: RunEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": str(event.run_id),
            "node_id": str(event.node_id) if event.node_id else None,
            "event_type": event.event_type,
            "timestamp": event.timestamp.isoformat(),
            "payload": event.payload,
        }
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")


class CompositeEventSink:
    """Fans RunEvent records out to multiple sinks (e.g. Postgres + JSONL + terminal)."""

    def __init__(self, sinks: list[EventSink]) -> None:
        self._sinks = sinks

    async def emit(self, event: RunEvent) -> None:
        for sink in self._sinks:
            await sink.emit(event)
