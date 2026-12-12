"""Node 2B: Commute Agent (ODsay public transit, walking for short trips)."""

from __future__ import annotations

from ..scoring import fmt_won
from ..state import WorkerTask
from ..tools import odsay
from ..trace import Tracer


def commute_agent(task: WorkerTask) -> dict:
    zone, school = task["zone"], task["school"]
    t = Tracer("Commute")
    route, source, error = odsay.route(zone["lat"], zone["lng"], school["lat"], school["lng"], hint=zone.get("mock_commute"))
    if error:
        t(f"{zone['name']}: ODsay 경고 — {error}", "warn")
    if route["mode"] == "walk":
        msg = f"{zone['name']} → 학교: 도보 {route['total_min']}분 (교통비 0원)"
    else:
        msg = (
            f"{zone['name']} → 학교: 편도 {route['total_min']}분 · {fmt_won(route['fare'])} · "
            f"환승 {route['transfers']}회 ({route['summary']})"
        )
    t(msg, "tool", zone_id=zone["zone_id"], source=source)
    return {
        "commute_data": {zone["zone_id"]: {"route": route, "source": source, "error": error}},
        "execution_trace": t.events,
    }
