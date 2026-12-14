"""Deterministic math (Node 3). Every number shown to the user comes from here,
never from the LLM.

    환산월세        = 월세 + 보증금 x 연 전환율 / 12
    월 통학 교통비  = 편도 요금 x (주 등교일 x 4주 x 왕복), 청년 기후동행카드 가격 상한
    실질 월 주거비  = 구역 환산월세 중앙값 + 월 통학 교통비
"""

from __future__ import annotations

import math

from .config import CONVERSION_RATE, MIN_RELIABLE_SAMPLES, PASS_CAP_KRW, RADIUS_M, WEEKS_PER_MONTH

AXES = ["cost", "commute", "quietness", "convenience", "food_study", "dynamic"]
AXIS_LABEL = {
    "cost": "실질 비용",
    "commute": "통학",
    "quietness": "정숙성",
    "convenience": "생활 편의",
    "food_study": "식사·카공",
    "dynamic": "맞춤 스팟",
}
AXIS_LABEL_EN = {
    "cost": "Real cost",
    "commute": "Commute",
    "quietness": "Quietness",
    "convenience": "Convenience",
    "food_study": "Food & Study",
    "dynamic": "Personal spots",
}

# key -> (weight inside the axis, count that earns full marks)
CONVENIENCE_ITEMS = {"CS2": (0.30, 6), "MT1": (0.10, 1), "HP8": (0.20, 5), "PM9": (0.15, 3), "다이소": (0.15, 1), "세탁소": (0.10, 2)}
FOOD_STUDY_ITEMS = {"FD6": (0.40, 60), "CE7": (0.35, 20), "스터디카페": (0.25, 3)}
NOISE_KEYWORDS = ["술집", "호프", "노래방", "PC방", "모텔"]
NOISE_WEIGHTS = {"술집": 1.0, "호프": 1.0, "노래방": 1.2, "PC방": 0.8, "모텔": 1.5}
NOISE_DECAY = 8.0  # quietness = 100 * exp(-weighted_count / NOISE_DECAY); 55 점 ~ 가중 소음시설 4.8곳


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
def converted_rent(deposit_krw: float, monthly_krw: float, rate: float = CONVERSION_RATE) -> float:
    return monthly_krw + deposit_krw * rate / 12


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def rent_distribution(deals: list[dict], rate: float = CONVERSION_RATE) -> dict:
    values = sorted(converted_rent(d["deposit_krw"], d["monthly_krw"], rate) for d in deals)
    if not values:
        return {"n": 0}
    p25, med, p75 = (percentile(values, q) for q in (0.25, 0.5, 0.75))
    return {
        "n": len(values),
        "p25": round(p25),
        "median": round(med),
        "p75": round(p75),
        "iqr": round(p75 - p25),
        "min": round(values[0]),
        "max": round(values[-1]),
    }


def monthly_trips(days_per_week: int, weeks: int = WEEKS_PER_MONTH) -> int:
    return int(days_per_week) * weeks * 2


def commute_cost(fare_one_way: int, days_per_week: int, cap: int = PASS_CAP_KRW) -> dict:
    trips = monthly_trips(days_per_week)
    raw = int(fare_one_way) * trips
    cost = min(raw, cap) if cap and raw > 0 else raw
    return {"trips": trips, "raw_krw": raw, "cost_krw": cost, "capped": cost < raw}


def commute_hours(one_way_min: float, days_per_week: int) -> float:
    return round(one_way_min * monthly_trips(days_per_week) / 60, 1)


# ---------------------------------------------------------------------------
# 0-100 scores
# ---------------------------------------------------------------------------
def linear(x: float, best: float, worst: float) -> float:
    """100 at `best`, 0 at `worst`, straight line between, clamped."""
    if best == worst:
        return 100.0 if x <= best else 0.0
    t = (x - worst) / (best - worst)
    return round(100 * min(1.0, max(0.0, t)), 1)


def cost_score(effective_krw: float, budget_krw: float) -> float:
    return linear(effective_krw, 0.75 * budget_krw, 1.35 * budget_krw)


def commute_score(minutes: float) -> float:
    return linear(minutes, 5, 50)


def _proximity(nearest_m: float | None, radius: float) -> float:
    if nearest_m is None:
        return 0.0
    return linear(nearest_m, 50, radius) / 100


def amenity_score(poi: dict, items: dict, radius: float) -> float:
    total, wsum = 0.0, 0.0
    for key, (weight, target) in items.items():
        entry = poi.get(key) or {"count": 0, "nearest_m": None}
        sat = min(1.0, entry["count"] / target) if target else 0.0
        prox = _proximity(entry["nearest_m"], radius) if entry["count"] else 0.0
        total += weight * (0.7 * sat + 0.3 * prox)
        wsum += weight
    return round(100 * total / wsum, 1) if wsum else 0.0


def noise_weighted(noise_counts: dict) -> float:
    return round(sum(NOISE_WEIGHTS.get(k, 1.0) * n for k, n in noise_counts.items()), 2)


def quietness_score(noise_counts: dict) -> float:
    return round(100 * math.exp(-noise_weighted(noise_counts) / NOISE_DECAY), 1)


def dynamic_score(dynamic: dict, radius: float = RADIUS_M["dynamic"]) -> float | None:
    if not dynamic:
        return None
    parts = []
    for entry in dynamic.values():
        if not entry["count"]:
            parts.append(0.0)
            continue
        parts.append(100 * (0.6 * linear(entry["nearest_m"] or radius, 150, radius) / 100 + 0.4 * min(1.0, entry["count"] / 2)))
    return round(sum(parts) / len(parts), 1)


def normalize_weights(weights: dict) -> dict:
    clean = {k: max(0.0, float(weights.get(k, 0))) for k in AXES}
    total = sum(clean.values()) or 1.0
    return {k: round(v / total, 3) for k, v in clean.items()}


def composite(scores: dict, weights: dict) -> float:
    used = {k: v for k, v in scores.items() if v is not None and k in weights}
    wsum = sum(weights[k] for k in used)
    if not wsum:
        return 0.0
    return round(sum(weights[k] * v for k, v in used.items()) / wsum, 1)


# ---------------------------------------------------------------------------
# Zone metrics, constraints, trade-offs
# ---------------------------------------------------------------------------
def zone_metrics(zone: dict, market: dict, commute: dict, commercial: dict, profile: dict) -> dict:
    days = profile["commute_days_per_week"]
    budget = profile["max_budget_converted_krw"]
    dist = market.get("distribution", {"n": 0})
    route = commute["route"]
    cc = commute_cost(route["fare"], days)
    rent_median = dist.get("median")
    effective = (rent_median + cc["cost_krw"]) if rent_median is not None else None

    conv = amenity_score(commercial["convenience"], CONVENIENCE_ITEMS, RADIUS_M["convenience"])
    food = amenity_score(commercial["food_study"], FOOD_STUDY_ITEMS, RADIUS_M["food_study"])
    scores = {
        "cost": cost_score(effective, budget) if effective is not None else 0.0,
        "commute": commute_score(route["total_min"]),
        "quietness": quietness_score(commercial["noise"]),
        "convenience": conv,
        "food_study": food,
        "dynamic": dynamic_score(commercial.get("dynamic", {})),
    }
    return {
        "zone_id": zone["zone_id"],
        "name": zone["name"],
        "dong": zone["dong"],
        "lawd_cd": zone["lawd_cd"],
        "lat": zone["lat"],
        "lng": zone["lng"],
        "tier": zone.get("tier", 1),
        "rent": dist,
        "rent_median": rent_median,
        "rent_window_months": market.get("window_months"),
        "rent_max_area": market.get("max_area_m2"),
        "commute_min": route["total_min"],
        "commute_mode": route["mode"],
        "commute_summary": route["summary"],
        "fare_one_way": route["fare"],
        "transfers": route["transfers"],
        "commute_cost": cc,
        "commute_hours_month": commute_hours(route["total_min"], days),
        "effective_cost": effective,
        "noise_weighted": noise_weighted(commercial["noise"]),
        "noise_counts": commercial["noise"],
        "noise_places": commercial.get("noise_places", []),
        "places": {k: v for k, v in commercial.get("dynamic", {}).items()},
        "amenity_counts": {
            "편의점": commercial["convenience"]["CS2"]["count"],
            "음식점": commercial["food_study"]["FD6"]["count"],
            "카페": commercial["food_study"]["CE7"]["count"],
        },
        "scores": scores,
        "composite": composite(scores, profile["weights"]),
        "sources": {
            "market": market.get("sources", {}),
            "commute": commute.get("source"),
            "commercial": commercial.get("sources", {}),
        },
    }


def check_constraints(m: dict, c: dict) -> list[dict]:
    """Hard constraints. Returns the failure reasons (empty list = pass)."""
    reasons = []
    n = m["rent"].get("n", 0)
    if n < MIN_RELIABLE_SAMPLES:
        text = f"실거래 {n}건뿐 (시세 신뢰 불가)" if n else "실거래 표본 없음"
        reasons.append({"type": "no_data", "gap": None, "text": text})
    elif m["rent_median"] > c["max_budget_krw"]:
        gap = m["rent_median"] - c["max_budget_krw"]
        reasons.append({"type": "budget", "gap": gap, "text": f"예산 {fmt_man(gap)} 초과"})
    if m["commute_min"] > c["max_commute_min"]:
        gap = m["commute_min"] - c["max_commute_min"]
        reasons.append({"type": "commute", "gap": gap, "text": f"통학 {gap}분 초과"})
    min_q = c.get("min_quietness") or 0
    if min_q and m["scores"]["quietness"] < min_q:
        gap = round(min_q - m["scores"]["quietness"], 1)
        reasons.append({"type": "quiet", "gap": gap, "text": f"정숙성 {gap}점 부족"})
    for req in c.get("required_places") or []:
        nearest = (m.get("places", {}).get(req["keyword"]) or {}).get("nearest_m")
        if nearest is None or nearest > req["max_m"]:
            gap = (nearest - req["max_m"]) if nearest is not None else None
            where = f"최근접 {nearest}m" if nearest is not None else "주변에 없음"
            reasons.append(
                {"type": "place", "keyword": req["keyword"], "gap": gap, "text": f"{req['keyword']} {req['max_m']}m 내 없음({where})"}
            )
    return reasons


def place_status(m: dict, required: list[dict]) -> list[dict]:
    """For cards: each required place with its nearest distance and pass/fail."""
    out = []
    for req in required or []:
        nearest = (m.get("places", {}).get(req["keyword"]) or {}).get("nearest_m")
        out.append({**req, "nearest_m": nearest, "ok": nearest is not None and nearest <= req["max_m"]})
    return out


def gap_size(reasons: list[dict], c: dict) -> float:
    """How far a zone is from passing (0 = passes). Used to rank near-misses."""
    total = 0.0
    for r in reasons:
        if r["type"] == "budget":
            total += r["gap"] / max(1, c["max_budget_krw"])
        elif r["type"] == "commute":
            total += r["gap"] / max(1, c["max_commute_min"])
        elif r["type"] == "quiet":
            total += r["gap"] / 100
        elif r["type"] == "place" and r["gap"] is not None:
            total += r["gap"] / 500
        else:
            total += 1.0
    return round(total, 3)


def tradeoff(a: dict, b: dict) -> dict:
    """a vs b, positive = a costs more / takes longer."""
    return {
        "effective_diff": (a["effective_cost"] or 0) - (b["effective_cost"] or 0),
        "rent_diff": (a["rent_median"] or 0) - (b["rent_median"] or 0),
        "commute_cost_diff": a["commute_cost"]["cost_krw"] - b["commute_cost"]["cost_krw"],
        "hours_diff": round(a["commute_hours_month"] - b["commute_hours_month"], 1),
        "minutes_diff": a["commute_min"] - b["commute_min"],
    }


# ---------------------------------------------------------------------------
# Formatting (Korean)
# ---------------------------------------------------------------------------
def fmt_man(krw: float | None, signed: bool = False) -> str:
    """60,500 -> '6.1만 원'"""
    if krw is None:
        return "-"
    if round(krw) == 0:
        return "0원"
    value = krw / 10_000
    text = f"{abs(value):.1f}".rstrip("0").rstrip(".")
    sign = ("+" if value > 0 else "-" if value < 0 else "") if signed else ("-" if value < 0 else "")
    return f"{sign}{text}만 원"


def fmt_won(krw: float) -> str:
    return f"{int(round(krw)):,}원"
