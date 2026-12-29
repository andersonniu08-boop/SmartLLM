"""Structured event sinks for CLI telemetry and Stage 2 MCP/UI consumers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from smartllm.types import SessionEvent


class EventSink(Protocol):
    """Receives append-only SessionEvent records during search execution."""

    async def emit(self, event: SessionEvent) -> None: ...


class JsonlEventSink:
    """Appends structured SessionEvent lines to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    async def emit(self, event: SessionEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "session_id": str(event.session_id),
            "node_id": str(event.node_id) if event.node_id else None,
            "seq_id": event.seq_id,
            "event_type": event.event_type,
            "timestamp": event.timestamp.isoformat(),
            "payload": event.payload,
        }
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")


class CompositeEventSink:
    """Fans SessionEvent records out to multiple sinks (e.g. Postgres + JSONL + terminal)."""

    def __init__(self, sinks: list[EventSink]) -> None:
        self._sinks = sinks

    async def emit(self, event: SessionEvent) -> None:
        for sink in self._sinks:
            await sink.emit(event)
