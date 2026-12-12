"""Browse-first mode: neighborhood archetypes and preference inference from likes.

Deterministic, like scoring.py. The user browses every zone around the school
without stating conditions, likes a few, and infer_preferences() turns those
likes into weights + hard-constraint suggestions for the agent search.
"""

from __future__ import annotations

import math
from statistics import mean, pstdev

from .scoring import AXIS_LABEL, normalize_weights

EXPLORE_KEYWORDS = ["헬스장", "스터디카페", "코인빨래방", "공원"]
BASE_WEIGHTS = {"cost": 0.30, "commute": 0.25, "quietness": 0.15, "convenience": 0.10, "food_study": 0.10, "dynamic": 0.10}

# Four dimensions a student browses by; "amenity" folds convenience + food/study.
DIMS = ["cost", "commute", "quietness", "amenity"]
DIM_LABEL = {"cost": "실질 비용", "commute": "통학", "quietness": "정숙성", "amenity": "상권"}
DIM_AXES = {"cost": ["cost"], "commute": ["commute"], "quietness": ["quietness"], "amenity": ["convenience", "food_study"]}
ARCHETYPE = {
    "cost": ("💰", "가성비형"),
    "commute": ("🚶", "통학 최강형"),
    "quietness": ("🌙", "조용한 주거형"),
    "amenity": ("🍜", "상권 풍부형"),
    "balanced": ("⚖️", "균형형"),
}
TRAIT = {"cost": "저렴한", "commute": "학교 가까운", "quietness": "조용한", "amenity": "상권이 풍부한"}


def dim_scores(m: dict) -> dict:
    s = m["scores"]
    return {
        "cost": s["cost"],
        "commute": s["commute"],
        "quietness": s["quietness"],
        "amenity": round((s["convenience"] + s["food_study"]) / 2, 1),
    }


def label_archetypes(metrics: dict[str, dict]) -> dict[str, dict]:
    """Each zone's strongest dimension relative to the other zones (z-score)."""
    dims = {zid: dim_scores(m) for zid, m in metrics.items()}
    stats = {}
    for d in DIMS:
        values = [v[d] for v in dims.values()]
        stats[d] = (mean(values), max(5.0, pstdev(values)))
    out = {}
    for zid, v in dims.items():
        z = {d: round((v[d] - stats[d][0]) / stats[d][1], 2) for d in DIMS}
        top = max(DIMS, key=lambda d: z[d])
        key = top if z[top] >= 0.35 else "balanced"
        emoji, label = ARCHETYPE[key]
        out[zid] = {"key": key, "emoji": emoji, "label": label, "z": z, "dims": v}
    return out


def infer_preferences(liked: list[str], metrics: dict[str, dict], days: int) -> dict | None:
    """Liked zones -> weights, budget, commute limit and quietness floor.

    Suggested limits are the loosest values among the liked zones, so the zones
    the student liked pass and the agent searches for similar or better ones.
    """
    liked = [z for z in liked if z in metrics and metrics[z].get("rent_median") is not None]
    if not liked:
        return None
    pool = {zid: dim_scores(m) for zid, m in metrics.items()}
    deltas = {
        d: round(mean(pool[z][d] for z in liked) - mean(v[d] for v in pool.values()), 1)
        for d in DIMS
    }
    weights = dict(BASE_WEIGHTS)
    for d, delta in deltas.items():
        factor = 1 + max(-0.6, min(1.5, delta / 25))
        for axis in DIM_AXES[d]:
            weights[axis] *= factor
    weights = normalize_weights(weights)

    rows = [metrics[z] for z in liked]
    budget = math.ceil(max(m["rent_median"] for m in rows) / 10_000) * 10_000
    commute = min(60, math.ceil(max(m["commute_min"] for m in rows) / 5) * 5)
    q_min = min(m["scores"]["quietness"] for m in rows)
    noise = deltas["quietness"] >= 10 and q_min >= 35
    min_quiet = max(35, min(70, int(q_min // 5 * 5))) if noise else 0

    ranked = sorted(deltas.items(), key=lambda kv: -kv[1])
    strong = [d for d, delta in ranked if delta >= 5][:2]
    weak = [d for d, delta in ranked if delta <= -8]
    traits = " · ".join(TRAIT[d] for d in strong) or "균형 잡힌"
    detail = ", ".join(f"{DIM_LABEL[d]} {deltas[d]:+.0f}점" for d in DIMS if abs(deltas[d]) >= 5)
    tolerate = f" ({'·'.join(DIM_LABEL[d] for d in weak)}은(는) 덜 중시)" if weak else ""
    summary = (
        f"찜한 {len(liked)}곳은 주변 평균보다 {detail or '전반적으로 비슷'} → {traits} 동네를 선호하시는 것 같아요{tolerate}."
    )
    return {
        "liked": liked,
        "liked_names": [metrics[z]["name"] for z in liked],
        "deltas": deltas,
        "weights": weights,
        "max_budget_krw": budget,
        "max_commute_min": commute,
        "noise_sensitive": noise,
        "min_quietness": min_quiet,
        "commute_days_per_week": days,
        "summary": summary,
        "weights_text": ", ".join(f"{AXIS_LABEL[k]} {v:.2f}" for k, v in sorted(weights.items(), key=lambda kv: -kv[1]) if v > 0),
    }
