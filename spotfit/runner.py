"""Run a graph once and stream trace events (used by the UI, CLI and eval)."""

from __future__ import annotations

import json
import time
from typing import Callable

from .config import RUNS_DIR, settings
from .graph import build_explore_graph, build_graph
from .tools import cache

DEMO_REQUEST = {
    "school_name": "중앙대학교 서울캠퍼스",
    "commute_days_per_week": 4,
    "max_budget_krw": 500_000,
    "max_commute_min": 15,
    "lifestyle_text": "밤에 소음에 엄청 예민해서 조용한 곳이어야 해요. 헬스장은 주 5회 가서 필수고, 카공도 자주 해요.",
}
EXPLORE_REQUEST = {"school_name": "중앙대학교 서울캠퍼스", "commute_days_per_week": 4, "lifestyle_text": ""}

# Presentation: 중앙대 다빈치캠퍼스 (안성), used by the UI, run_cli.py and warm_cache.py.
# DEMO_REQUEST above stays on the Seoul pool the tests and eval tables are tuned to.
# 38만 is below every 안성 zone with reliable rent (원룸촌 40.6만, 2026-09~11 실거래), so nothing
# passes and the critic relaxes; budget +7만 brings back the two 원룸촌 behind the 후문.
PRESENTATION_REQUEST = {
    "school_name": "중앙대학교 다빈치캠퍼스",
    "commute_days_per_week": 4,
    "max_budget_krw": 380_000,
    "max_commute_min": 15,
    "lifestyle_text": "헬스장은 주 5회 가서 필수예요.",
}
PRESENTATION_EXPLORE = {"school_name": PRESENTATION_REQUEST["school_name"], "commute_days_per_week": 4, "lifestyle_text": ""}

_graphs: dict[str, object] = {}


def graph(kind: str = "search"):
    if kind not in _graphs:
        _graphs[kind] = build_graph() if kind == "search" else build_explore_graph()
    return _graphs[kind]


def _run(kind: str, request: dict, on_event: Callable[[dict], None] | None, save: bool) -> dict:
    cache.reset_stats()
    started = time.time()
    final: dict = {}
    for mode, chunk in graph(kind).stream({"request": request, "execution_trace": []}, stream_mode=["custom", "values"]):
        if mode == "custom" and on_event and "trace" in chunk:
            on_event(chunk["trace"])
        elif mode == "values":
            final = chunk
    final = dict(final)
    final["run_meta"] = {
        "kind": kind,
        "elapsed_sec": round(time.time() - started, 2),
        "data_mode": settings.data_mode,
        "api_sources": cache.summarize_stats(),
        "api_stats": dict(cache.stats),
        "keys": settings.key_status(),
        "llm": settings.llm_enabled(),
    }
    if save:
        RUNS_DIR.mkdir(exist_ok=True)
        path = RUNS_DIR / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(final, ensure_ascii=False, indent=1, default=str), "utf-8")
        final["run_meta"]["saved_to"] = str(path)
    return final


def run(request: dict, on_event: Callable[[dict], None] | None = None, save: bool = True) -> dict:
    """Condition-first search (Planner -> workers -> Scorer -> Critic/Loop B -> Synthesizer)."""
    return _run("search", request, on_event, save)


def run_explore(request: dict, on_event: Callable[[dict], None] | None = None, save: bool = True) -> dict:
    """Browse-first mode (explore planner -> workers -> profiler)."""
    return _run("explore", request, on_event, save)
