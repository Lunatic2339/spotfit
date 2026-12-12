"""Node 4: Constraint Critic & Relaxation Router (Loop B).

    >= 2 zones pass            -> Synthesizer
    0-1 pass, retry < 2        -> diagnose why zones failed, build relaxation tracks
                                  (commute +10 min with outer zones / budget +70k / quietness -15),
                                  evaluate them (new zones go back to the workers)
    0-1 pass, retry == 2       -> Synthesizer, best effort (closest zones)
Among tracks the critic keeps the one with the most passing zones, then the best
top-3 score minus a penalty that grows with how much the user's heavier-weighted
constraint was relaxed.
"""

from __future__ import annotations

import copy
from collections import Counter

from .. import zones
from ..config import (
    BUDGET_RELAX_KRW,
    COMMUTE_RELAX_MIN,
    DYNAMIC_FETCH_M,
    MAX_RELAX_RETRY,
    MIN_PASSED_ZONES,
    PLACE_RELAX_M,
    QUIET_RELAX_PTS,
)
from ..scoring import fmt_man
from ..state import SpotFitState
from ..trace import Tracer

REASON_LABEL = {
    "budget": "예산 초과",
    "commute": "통학 초과",
    "quiet": "소음 위험",
    "place": "필수 장소 부족",
    "no_data": "시세 표본 없음",
}


def diagnose(result: dict) -> dict:
    counts, sole = Counter(), Counter()
    for reasons in result["failed"].values():
        types = {r["type"] for r in reasons}
        counts.update(types)
        if len(types) == 1:
            sole.update(types)
    return {"counts": dict(counts), "sole": dict(sole)}


def diagnosis_text(diag: dict) -> str:
    parts = []
    for key in ("budget", "commute", "quiet", "place", "no_data"):
        n = diag["counts"].get(key, 0)
        if n:
            s = diag["sole"].get(key, 0)
            parts.append(f"{REASON_LABEL[key]} {n}곳" + (f"(단독 사유 {s})" if s else ""))
    return ", ".join(parts) or "탈락 없음"


def relax_penalty(track: dict, weights: dict, base: dict) -> float:
    penalty = 0.0
    for r in track["relaxations"]:
        if r["type"] == "budget":
            penalty += weights.get("cost", 0) * r["delta"] / max(1, base["max_budget_krw"])
        elif r["type"] == "commute":
            penalty += weights.get("commute", 0) * r["delta"] / max(1, base["max_commute_min"])
        elif r["type"] == "quiet":
            penalty += weights.get("quietness", 0) * r["delta"] / 100
        elif r["type"] == "place":
            penalty += weights.get("dynamic", 0) * r["delta"] / 500
    return round(50 * penalty, 2)


def track_value(track: dict, result: dict, evals: dict, weights: dict, base: dict) -> tuple:
    top = [evals[z]["composite"] for z in result["passed"][:3]]
    mean = sum(top) / len(top) if top else 0.0
    return (min(len(result["passed"]), 3), round(mean - relax_penalty(track, weights, base), 2))


def _relaxed(base: dict, kinds: set[str]) -> tuple[dict, list[dict]]:
    c, relax = dict(base), []
    if "commute" in kinds:
        c["max_commute_min"] = base["max_commute_min"] + COMMUTE_RELAX_MIN
        relax.append({"type": "commute", "delta": COMMUTE_RELAX_MIN, "text": f"통학 +{COMMUTE_RELAX_MIN}분"})
    if "budget" in kinds:
        c["max_budget_krw"] = base["max_budget_krw"] + BUDGET_RELAX_KRW
        relax.append({"type": "budget", "delta": BUDGET_RELAX_KRW, "text": f"예산 +{fmt_man(BUDGET_RELAX_KRW)}"})
    if "quiet" in kinds and base.get("min_quietness"):
        c["min_quietness"] = max(0, base["min_quietness"] - QUIET_RELAX_PTS)
        relax.append({"type": "quiet", "delta": QUIET_RELAX_PTS, "text": f"정숙성 기준 -{QUIET_RELAX_PTS}점"})
    if "place" in kinds and base.get("required_places"):
        c["required_places"] = [
            {**r, "max_m": min(DYNAMIC_FETCH_M, r["max_m"] + PLACE_RELAX_M)} for r in base["required_places"]
        ]
        names = "·".join(r["keyword"] for r in base["required_places"])
        relax.append({"type": "place", "delta": PLACE_RELAX_M, "text": f"{names} 반경 +{PLACE_RELAX_M}m"})
    return c, relax


def plan_tracks(state: SpotFitState, rs: dict, diag: dict, best: dict) -> tuple[list[dict], list[dict]]:
    """Return (new tracks, zones to add from the reserve)."""
    base = rs["base_constraints"]
    rnd = rs["round"]
    counts = diag["counts"]
    known_ids = [z["zone_id"] for z in state["candidate_zones"]]
    reserve = list(state.get("zone_reserve") or [])
    tracks: list[dict] = []
    added: list[dict] = []

    if rnd == 1:
        base_ids = list(best["zone_ids"])
        if counts.get("budget") or counts.get("commute"):
            # cheaper neighborhoods sit farther out: relax commute AND widen the radius
            added = reserve if counts.get("budget") else []
            c, relax = _relaxed(base, {"commute"})
            if added:
                relax.append({"type": "expand", "delta": len(added), "text": f"외곽 생활권 {len(added)}곳 추가"})
            tracks.append(
                {
                    "id": "R1-commute",
                    "label": f"통학 +{COMMUTE_RELAX_MIN}분" + (" · 외곽 확장" if added else ""),
                    "constraints": c,
                    "zone_ids": base_ids + [z["zone_id"] for z in added],
                    "relaxations": relax,
                }
            )
        if counts.get("budget"):
            c, relax = _relaxed(base, {"budget"})
            tracks.append({"id": "R1-budget", "label": f"예산 +{fmt_man(BUDGET_RELAX_KRW)}", "constraints": c, "zone_ids": base_ids, "relaxations": relax})
        if counts.get("quiet") and counts["quiet"] >= max(counts.get("budget", 0), counts.get("commute", 0)):
            c, relax = _relaxed(base, {"quiet"})
            tracks.append({"id": "R1-quiet", "label": f"정숙성 기준 -{QUIET_RELAX_PTS}점", "constraints": c, "zone_ids": base_ids, "relaxations": relax})
        if counts.get("place") and (diag["sole"].get("place") or counts["place"] >= max(counts.values())):
            c, relax = _relaxed(base, {"place"})
            tracks.append({"id": "R1-place", "label": relax[0]["text"], "constraints": c, "zone_ids": base_ids, "relaxations": relax})
    if not tracks:  # round 2 (or nothing specific): combine every relaxation tried so far
        kinds = {r["type"] for tr in rs["tracks"] for r in tr["relaxations"]} - {"expand"}
        kinds |= {k for k in ("budget", "commute", "quiet", "place") if counts.get(k)}
        added = reserve
        c, relax = _relaxed(base, kinds)
        if added:
            relax.append({"type": "expand", "delta": len(added), "text": f"외곽 생활권 {len(added)}곳 추가"})
        core = [r["text"] for r in relax if r["type"] != "expand"]
        tracks.append(
            {
                "id": f"R{rnd}-combined",
                "label": ("복합 완화: " + " + ".join(core)) if core else "외곽 생활권 확장",
                "constraints": c,
                "zone_ids": known_ids + [z["zone_id"] for z in added],
                "relaxations": relax,
            }
        )
    for tr in tracks:
        tr["round"] = rnd
    return tracks, added


def critic_node(state: SpotFitState) -> dict:
    t = Tracer("Critic")
    rs = copy.deepcopy(state["relaxation_state"])
    results, evals = state["track_results"], state["zone_evaluations"]
    weights, base = state["user_profile"]["weights"], rs["base_constraints"]

    active = [tr for tr in rs["tracks"] if tr["round"] == rs["round"]]
    ranked = sorted(active, key=lambda tr: track_value(tr, results[tr["id"]], evals, weights, base), reverse=True)
    best = ranked[0]
    res = results[best["id"]]
    n_pass = len(res["passed"])

    if len(active) > 1:
        t(
            "트랙 비교 — "
            + " vs ".join(
                f"{tr['label']}: 통과 {len(results[tr['id']]['passed'])}곳"
                f"(가치 {track_value(tr, results[tr['id']], evals, weights, base)[1]:.1f})"
                for tr in ranked
            ),
            "decision",
        )

    if n_pass >= MIN_PASSED_ZONES or rs["retry_count"] >= MAX_RELAX_RETRY:
        rs["chosen_track"] = best["id"]
        rs["applied_relaxations"] = best["relaxations"]
        if n_pass >= MIN_PASSED_ZONES:
            what = "원래 조건 그대로" if best["id"] == "base" else f"'{best['label']}' 트랙 채택"
            t(f"{what} → 통과 {n_pass}곳, Trade-off Synthesizer로 전달", "decision")
        else:
            t(
                f"완화 한도({MAX_RELAX_RETRY}회) 도달, 통과 {n_pass}곳 → 조건에 가장 근접한 구역으로 best-effort 리포트",
                "warn",
            )
        return {"relaxation_state": rs, "route": "synthesize", "execution_trace": t.events}

    diag = diagnose(res)
    t(
        f"{best['label']} 필터 결과: 조건 100% 충족 {n_pass}/{res['evaluated']}곳 — {diagnosis_text(diag)}",
        "warn",
        diagnosis=diag,
    )
    rs["retry_count"] += 1
    rs["round"] += 1
    tracks, added = plan_tracks(state, rs, diag, best)
    rs["tracks"] += tracks

    refined = []
    for z in added:
        z, notes = zones.refine_zone(z, state["school"])
        refined.append(z)
        for note in notes:
            t(note, "tool")
    names = ", ".join(z["name"] for z in refined)
    t(
        f"[Loop B] Reflection #{rs['retry_count']}: 완화 트랙 {len(tracks)}개 생성 → "
        + " / ".join(f"T{i + 1} {tr['label']}" for i, tr in enumerate(tracks)),
        "reflect",
        tracks=[{"id": tr["id"], "label": tr["label"], "relaxations": tr["relaxations"]} for tr in tracks],
    )
    known = {z["zone_id"] for z in state["candidate_zones"]}
    pending = [z["zone_id"] for z in refined if z["zone_id"] not in known]
    update = {"relaxation_state": rs, "execution_trace": t.events}
    if pending:
        t(f"[Loop B] 외곽 후보 {len(pending)}곳({names}) 병렬 재평가 요청 → {3 * len(pending)}개 작업 Fan-out", "reflect")
        update.update(
            candidate_zones=state["candidate_zones"] + refined,
            zone_reserve=[z for z in state.get("zone_reserve", []) if z["zone_id"] not in pending],
            pending_zone_ids=pending,
            route="expand",
        )
    else:
        t("[Loop B] 추가 수집 없이 완화 조건으로 재필터링", "reflect")
        update.update(pending_zone_ids=[], route="rescore")
    return update
