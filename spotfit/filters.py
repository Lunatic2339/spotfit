"""Step ②: hard conditions added one at a time over the browsed zones.

Deterministic, like scoring.py. The student adds conditions one by one ("예산 50만",
"통학 20분", "헬스장 도보 5분", "밤에 조용한 곳"). Every zone that breaks a condition
is eliminated with the reason. When fewer than MIN_PASSED_ZONES are left, the
critic's relaxation steps (Loop B) are tried one condition at a time to show what
would bring zones back.

A condition:
    {"type": "budget",  "value": 500_000}                  환산월세 중앙값 <= value
    {"type": "commute", "value": 20}                       편도 통학 <= value 분
    {"type": "quiet",   "value": 55}                       정숙성 >= value
    {"type": "place",   "keyword": "헬스장", "max_m": 375}  가장 가까운 곳 <= max_m
plus "source": where it came from (입력 / 찜 추론 / 데모 ...) and, when typed, "text".
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

from .agents.critic import diagnose, diagnosis_text
from .agents.planner import RULES, _distance_m
from .config import (
    BUDGET_RELAX_KRW,
    COMMUTE_RELAX_MIN,
    DYNAMIC_FETCH_M,
    MIN_PASSED_ZONES,
    MIN_RELIABLE_SAMPLES,
    PLACE_RELAX_M,
    QUIET_RELAX_PTS,
    RADIUS_M,
)
from .scoring import fmt_man
from .tools import kakao

QUIET_DEFAULT = 55  # the floor the planner's rules give a noise-sensitive student
QUIET_WORDS = ("조용", "소음", "시끄", "예민", "잠귀", "층간", "숙면", "정숙")
PLACE_TRIGGERS = [(trig, kw) for triggers, _, kws, _ in RULES for kw in kws for trig in triggers]
SEGMENT_SPLIT = re.compile(r"[,.!?\n/;]|\s그리고\s")


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def label(c: dict) -> str:
    if c["type"] == "budget":
        return f"예산(환산월세) ≤ {fmt_man(c['value'])}"
    if c["type"] == "commute":
        return f"편도 통학 ≤ {c['value']}분"
    if c["type"] == "quiet":
        return f"정숙성 ≥ {c['value']}점"
    return f"{c['keyword']} {c['max_m']}m 이내"


def same_slot(a: dict, b: dict) -> bool:
    """One condition per type, and per keyword for places."""
    return a["type"] == b["type"] and (a["type"] != "place" or a["keyword"] == b["keyword"])


# ---------------------------------------------------------------------------
# Parsing what the student typed
# ---------------------------------------------------------------------------
def _places_in(segment: str, extra_keywords: list[str]) -> list[str]:
    found = [kw for trig, kw in PLACE_TRIGGERS if trig in segment]
    found += [kw for kw in extra_keywords if kw.lower() in segment]
    return list(dict.fromkeys(found))


def parse(text: str, extra_keywords: list[str] = ()) -> list[dict]:
    """One input line -> the conditions it states. Empty list = nothing understood.

    In this input every place mentioned is a condition: within the distance the
    line gives ("도보 5분" = 375 m, "300m"), else REQUIRED_PLACE_M. Minutes next to
    통학/학교/등교 are the commute limit, as are bare minutes when no place is named.
    """
    out: list[dict] = []
    for raw in SEGMENT_SPLIT.split(text or ""):
        seg = raw.strip().lower()
        if not seg:
            continue
        budget = re.search(r"(\d+(?:\.\d+)?)\s*만", seg)
        if not budget and any(w in seg for w in ("예산", "월세")):
            budget = re.search(r"(\d+(?:\.\d+)?)", seg)
        if budget:
            out.append({"type": "budget", "value": int(round(float(budget.group(1)) * 10_000))})
            seg = seg.replace(budget.group(0), " ")

        commute = re.search(r"(?:통학|학교|등교|편도)\D{0,5}?(\d+)\s*분", seg)
        places = _places_in(seg, list(extra_keywords))
        if not commute and not places:
            commute = re.search(r"(\d+)\s*분", seg)
        if commute:
            out.append({"type": "commute", "value": int(commute.group(1))})
            seg = seg.replace(commute.group(0), " ")
        out += [{"type": "place", "keyword": kw, "max_m": _distance_m(seg)} for kw in places]

        if any(w in seg for w in QUIET_WORDS):
            floor = re.search(r"정숙성?\D*(\d+)", seg)
            out.append({"type": "quiet", "value": int(floor.group(1)) if floor else QUIET_DEFAULT})
    for c in out:
        c["text"] = text.strip()
    deduped: list[dict] = []
    for c in out:
        deduped = [d for d in deduped if not same_slot(d, c)] + [c]
    return deduped


def merge(conditions: list[dict], new: list[dict]) -> tuple[list[dict], list[str]]:
    """Add new conditions; a new one replaces the old one of the same slot."""
    out, notes = list(conditions), []
    for c in new:
        old = next((d for d in out if same_slot(d, c)), None)
        if old:
            out[out.index(old)] = c
            notes.append(f"{label(old)} → {label(c)}로 바꿨어요")
        else:
            out.append(c)
            notes.append(f"{label(c)} 추가")
    return out, notes


# ---------------------------------------------------------------------------
# Elimination
# ---------------------------------------------------------------------------
def fails(m: dict, c: dict) -> dict | None:
    """The reason zone m breaks condition c (same shape as scoring.check_constraints), or None."""
    if c["type"] == "budget":
        n = m["rent"].get("n", 0)
        if n < MIN_RELIABLE_SAMPLES or m.get("rent_median") is None:  # same rule as scoring.check_constraints
            return {"type": "no_data", "gap": None, "text": f"실거래 {n}건뿐 (시세 신뢰 불가)" if n else "실거래 표본 없음"}
        gap = m["rent_median"] - c["value"]
        return {"type": "budget", "gap": gap, "text": f"예산 {fmt_man(gap)} 초과"} if gap > 0 else None
    if c["type"] == "commute":
        gap = m["commute_min"] - c["value"]
        return {"type": "commute", "gap": gap, "text": f"통학 {gap}분 초과"} if gap > 0 else None
    if c["type"] == "quiet":
        gap = round(c["value"] - m["scores"]["quietness"], 1)
        return {"type": "quiet", "gap": gap, "text": f"정숙성 {gap}점 부족"} if gap > 0 else None
    nearest = (m.get("places", {}).get(c["keyword"]) or {}).get("nearest_m")
    if nearest is not None and nearest <= c["max_m"]:
        return None
    where = f"최근접 {nearest}m" if nearest is not None else f"{DYNAMIC_FETCH_M}m 내 없음"
    gap = nearest - c["max_m"] if nearest is not None else None
    return {"type": "place", "keyword": c["keyword"], "gap": gap, "text": f"{c['keyword']} {c['max_m']}m 내 없음({where})"}


def apply(metrics: dict[str, dict], conditions: list[dict]) -> dict:
    """Conditions in the order they were added.

    steps[i]: zones condition i rules out on its own ("failed") and the ones it
    removes from what was still left ("removed"), so the funnel reads in order.
    """
    reasons: dict[str, list[dict]] = {zid: [] for zid in metrics}
    alive = set(metrics)
    steps = []
    for c in conditions:
        failed = []
        for zid, m in metrics.items():
            r = fails(m, c)
            if r:
                failed.append(zid)
                reasons[zid].append(r)
        removed = [z for z in failed if z in alive]
        alive -= set(failed)
        steps.append({"condition": c, "failed": failed, "removed": removed, "left": len(alive)})
    return {
        "remaining": [z for z in metrics if not reasons[z]],
        "reasons": {z: r for z, r in reasons.items() if r},
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Loop B for step ②: what would bring zones back
# ---------------------------------------------------------------------------
def relax(c: dict) -> tuple[dict, str] | None:
    """One critic step for one condition (same step sizes as agents/critic.py)."""
    if c["type"] == "budget":
        return {**c, "value": c["value"] + BUDGET_RELAX_KRW}, f"예산 +{fmt_man(BUDGET_RELAX_KRW)}"
    if c["type"] == "commute":
        return {**c, "value": c["value"] + COMMUTE_RELAX_MIN}, f"통학 +{COMMUTE_RELAX_MIN}분"
    if c["type"] == "quiet":
        if c["value"] <= 0:
            return None
        return {**c, "value": max(0, c["value"] - QUIET_RELAX_PTS)}, f"정숙성 기준 -{QUIET_RELAX_PTS}점"
    if c["max_m"] >= DYNAMIC_FETCH_M:
        return None
    return {**c, "max_m": min(DYNAMIC_FETCH_M, c["max_m"] + PLACE_RELAX_M)}, f"{c['keyword']} 반경 +{PLACE_RELAX_M}m"


def suggest(metrics: dict[str, dict], conditions: list[dict]) -> dict | None:
    """None when enough zones are left. Otherwise the diagnosis and the options,
    smallest change first: relax one condition, relax them all, drop one."""
    out = apply(metrics, conditions)
    if not conditions or len(out["remaining"]) >= MIN_PASSED_ZONES:
        return None
    options = []
    for i, c in enumerate(conditions):
        step = relax(c)
        if step:
            new = conditions[:i] + [{**step[0], "source": "Critic 완화"}] + conditions[i + 1 :]
            options.append({"kind": "relax", "label": step[1], "conditions": new})
    # like the critic's round 2: when no single step leaves enough zones, relax them all at once
    if max((len(apply(metrics, o["conditions"])["remaining"]) for o in options), default=0) < MIN_PASSED_ZONES:
        steps = [(relax(c), c) for c in conditions]
        new = [{**s[0], "source": "Critic 완화"} if s else c for s, c in steps]
        names = [s[1] for s, _ in steps if s]
        if len(names) > 1:
            options.append({"kind": "combined", "label": "복합 완화: " + " + ".join(names), "conditions": new})
    for i, c in enumerate(conditions):
        options.append({"kind": "drop", "label": f"'{label(c)}' 빼기", "conditions": conditions[:i] + conditions[i + 1 :]})
    for o in options:
        o["remaining"] = apply(metrics, o["conditions"])["remaining"]
    order = {"relax": 0, "combined": 1, "drop": 2}
    gained = [o for o in options if len(o["remaining"]) > len(out["remaining"])]
    gained.sort(key=lambda o: (order[o["kind"]], -len(o["remaining"])))
    return {
        "left": len(out["remaining"]),
        "diagnosis": diagnosis_text(diagnose({"failed": out["reasons"]})),
        "options": gained,
    }


# ---------------------------------------------------------------------------
# Places the browse run did not fetch
# ---------------------------------------------------------------------------
def ensure_places(metrics: dict[str, dict], conditions: list[dict]) -> list[str]:
    """Kakao keyword search for place conditions the browse run did not cover.
    Updates metrics in place (same shape as the commercial worker's dynamic entry)."""
    missing = sorted(
        {c["keyword"] for c in conditions if c["type"] == "place"}
        - {kw for m in metrics.values() for kw in m.get("places", {})}
    )
    if not missing:
        return []
    jobs = [(zid, kw) for zid in metrics for kw in missing]

    def run(job):
        m = metrics[job[0]]
        return kakao.search_keyword(job[1], m["lat"], m["lng"], DYNAMIC_FETCH_M)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, jobs))
    for (zid, kw), (payload, _source, _error) in zip(jobs, results):
        places = [p for p in (payload or {}).get("places", []) if p.get("distance_m") is not None]
        metrics[zid].setdefault("places", {})[kw] = {
            "count": sum(p["distance_m"] <= RADIUS_M["dynamic"] for p in places),
            "count_wide": (payload or {}).get("total_count", 0),
            "nearest_m": min((p["distance_m"] for p in places), default=None),
            "places": [{k: p.get(k) for k in ("id", "name", "lat", "lng", "distance_m", "url")} for p in places],
        }
    return missing


# ---------------------------------------------------------------------------
# Handing the conditions to the agent search
# ---------------------------------------------------------------------------
def search_request(
    conditions: list[dict],
    metrics: dict[str, dict],
    school_name: str,
    days: int,
    keywords: list[str],
    preference: dict | None = None,
) -> dict:
    """The agent search request for these conditions. A limit the student did not set
    is opened to the loosest zone, so it filters nothing."""
    by_type = {c["type"]: c for c in conditions if c["type"] != "place"}
    rents = [m["rent_median"] for m in metrics.values() if m.get("rent_median") is not None]
    loose_budget = math.ceil(max(rents, default=1_000_000) / 10_000) * 10_000
    loose_commute = math.ceil(max((m["commute_min"] for m in metrics.values()), default=60) / 5) * 5
    typed = [c["text"] for c in conditions if c.get("text")]
    request = {
        "school_name": school_name,
        "commute_days_per_week": days,
        "max_budget_krw": by_type["budget"]["value"] if "budget" in by_type else loose_budget,
        "max_commute_min": by_type["commute"]["value"] if "commute" in by_type else loose_commute,
        "lifestyle_text": " / ".join(dict.fromkeys(typed)),
        "min_quietness_override": by_type["quiet"]["value"] if "quiet" in by_type else 0,
        "required_places_override": [
            {"keyword": c["keyword"], "max_m": c["max_m"]} for c in conditions if c["type"] == "place"
        ],
        "default_keywords": list(keywords),
        "seed_zone_ids": apply(metrics, conditions)["remaining"],
    }
    if preference:
        request.update(weights_override=preference["weights"], preference_note=preference["note"])
    return request
