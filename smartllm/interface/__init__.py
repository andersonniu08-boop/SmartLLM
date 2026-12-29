"""Headless CLI and structured event streaming interface."""

from smartllm.interface.events import CompositeEventSink, EventSink, JsonlEventSink

__all__ = ["CompositeEventSink", "EventSink", "JsonlEventSink"]
