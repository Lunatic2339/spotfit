"""Execution trace: every agent step becomes one event.

Events are pushed live to the UI through LangGraph's custom stream
(get_stream_writer) and also returned in state["execution_trace"].
"""

from __future__ import annotations

import time

_delay = 0.0  # Fake-Live pacing (seconds per event), set by the UI


def set_delay(seconds: float) -> None:
    global _delay
    _delay = max(0.0, float(seconds))


def emit(agent: str, msg: str, level: str = "info", **data) -> dict:
    """level: info | tool | reflect | warn | decision | result"""
    event = {"ts": round(time.time(), 3), "agent": agent, "level": level, "msg": msg}
    if data:
        event["data"] = data
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()({"trace": event})
    except Exception:  # outside a graph run (tests, scripts)
        pass
    if _delay:
        time.sleep(_delay)
    return event


class Tracer:
    """Collects the events of one node so the node can return them."""

    def __init__(self, agent: str):
        self.agent = agent
        self.events: list[dict] = []

    def __call__(self, msg: str, level: str = "info", **data) -> dict:
        event = emit(self.agent, msg, level, **data)
        self.events.append(event)
        return event
