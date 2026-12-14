"""Browse-first mode nodes.

    explore_planner  every zone around the school, no hard constraints;
                     place keywords from the student's text (or common defaults)
    (same Market / Commute / Commercial workers, fanned out with Send)
    profiler         deterministic zone profiles + neighborhood archetypes
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from ..config import MIN_RELIABLE_SAMPLES
from ..explore import BASE_WEIGHTS, EXPLORE_KEYWORDS, label_archetypes
from ..scoring import fmt_man, normalize_weights, place_status, zone_metrics
from ..state import SpotFitState
from ..trace import Tracer
from .planner import parse_lifestyle, plan_zones, required_text, resolve_school


def _short(name: str) -> str:
    return name.split("·")[0]


def explore_planner_node(state: SpotFitState) -> dict:
    t = Tracer("Planner")
    req = state["request"]
    school, pool = resolve_school(req["school_name"], t)
    text = (req.get("lifestyle_text") or "").strip()
    parsed = parse_lifestyle(text) if text else None
    from_text = bool(parsed and parsed["dynamic_keywords"])
    keywords = parsed["dynamic_keywords"] if from_text else list(EXPLORE_KEYWORDS)
    required = parsed["required_places"] if parsed else []

    t(f"둘러보기 모드: 조건 없이 {school['name']} 주변 생활권 전체를 조사합니다", "decision")
    t(f"지도에 함께 표시할 장소: {keywords} ({'입력에서 추출' if from_text else '기본값'})", "info")
    if required:
        t(f"필수 장소: {required_text(required)} → 구역별 충족 여부 표시", "info")
    zones_, _, source = plan_zones(school, pool, t, everything=True)
    t(f"생활권 {len(zones_)}곳({source}) × 워커 3종 = {3 * len(zones_)}개 작업 병렬 실행", "info")

    weights = dict(BASE_WEIGHTS)
    if not keywords:
        weights["dynamic"] = 0.0
    profile = {
        "school_name": school["name"],
        "school_coords": {"lat": school["lat"], "lng": school["lng"]},
        "commute_days_per_week": int(req.get("commute_days_per_week", 4)),
        "max_budget_converted_krw": 0,  # set by the profiler from the local market
        "max_commute_min": 0,
        "min_quietness": 0,
        "noise_sensitive": False,
        "lifestyle_text": text,
        "weights": normalize_weights(weights),
        "dynamic_keywords": keywords,
        "required_places": required,
        "parse_method": parsed["method"] if parsed else "default",
    }
    return {
        "school": school,
        "user_profile": profile,
        "candidate_zones": zones_,
        "zone_reserve": [],
        "pending_zone_ids": [z["zone_id"] for z in zones_],
        "execution_trace": t.events,
    }


def profiler_node(state: SpotFitState) -> dict:
    t = Tracer("Profiler")
    profile = dict(state["user_profile"])
    market, commute, commercial = state["market_data"], state["commute_data"], state["commercial_data"]
    zones_ = [z for z in state["candidate_zones"] if z["zone_id"] in market and z["zone_id"] in commute and z["zone_id"] in commercial]

    medians = [market[z["zone_id"]]["distribution"]["median"] for z in zones_ if market[z["zone_id"]]["distribution"].get("n")]
    # Cost scores are relative to the local market when the student gave no budget
    profile["max_budget_converted_krw"] = int(round(median(medians) / 10_000) * 10_000) if medians else 550_000

    metrics = {z["zone_id"]: zone_metrics(z, market[z["zone_id"]], commute[z["zone_id"]], commercial[z["zone_id"]], profile) for z in zones_}
    archetypes = label_archetypes(metrics)
    required = profile.get("required_places") or []
    for zid, m in metrics.items():
        m["archetype"] = archetypes[zid]
        m["required_status"] = place_status(m, required)

    t(
        f"{len(metrics)}개 생활권 프로필 완성 — 환산월세·실질 월 주거비·통학·소음·상권 (Python 계산, 기준 시세 {fmt_man(profile['max_budget_converted_krw'])})",
        "tool",
    )
    groups: dict[str, list[str]] = defaultdict(list)
    for m in metrics.values():
        a = m["archetype"]
        groups[f"{a['emoji']} {a['label']}"].append(_short(m["name"]))
    t("유형 분류: " + " · ".join(f"{k} {len(v)}곳({', '.join(v)})" for k, v in groups.items()), "result")

    priced = [m for m in metrics.values() if m["effective_cost"] is not None and m["rent"].get("n", 0) >= MIN_RELIABLE_SAMPLES]
    thin = [m["name"] for m in metrics.values() if m["rent"].get("n", 0) < MIN_RELIABLE_SAMPLES]
    if thin:
        t(f"실거래 {MIN_RELIABLE_SAMPLES}건 미만이라 시세를 믿을 수 없는 구역: {', '.join(thin)} (가격 비교에서 제외)", "warn")
    if priced:
        cheap = min(priced, key=lambda m: m["effective_cost"])
        close = min(metrics.values(), key=lambda m: m["commute_min"])
        quiet = max(metrics.values(), key=lambda m: m["scores"]["quietness"])
        t(
            f"가장 저렴: {cheap['name']} {fmt_man(cheap['effective_cost'])} · 가장 가까움: {close['name']} {close['commute_min']}분 · "
            f"가장 조용: {quiet['name']} 정숙성 {quiet['scores']['quietness']:.0f}",
            "result",
        )
    for r in required:
        ok = sum(1 for m in metrics.values() for s in m["required_status"] if s["keyword"] == r["keyword"] and s["ok"])
        t(f"{r['keyword']} {r['max_m']}m 이내 충족: {ok}/{len(metrics)}곳", "result")
    t("상권별 실질 월 주거비(환산월세 + 통학 교통비) 계산 완료 → '② 조건 걸기'에서 원하는 조건을 하나씩 걸어 보세요", "decision")
    return {
        "user_profile": profile,
        "zone_evaluations": metrics,
        "explore": {
            "budget_ref": profile["max_budget_converted_krw"],
            "keywords": profile["dynamic_keywords"],
            "required": required,
            "groups": dict(groups),
        },
        "execution_trace": t.events,
    }
