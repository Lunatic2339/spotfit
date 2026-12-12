"""Node 2A: Market Agent with Loop A (data-sparsity reflection).

Collect small-unit 월세 deals of the zone's 법정동. If fewer than MIN_SAMPLES,
widen the window 3 -> 6 -> 12 months, then the area limit 33 -> 50 m2, and retry.
"""

from __future__ import annotations

from ..config import LOOP_A_STEPS, MAX_DEPOSIT_KRW, MIN_SAMPLES
from ..scoring import fmt_man, rent_distribution
from ..state import WorkerTask
from ..tools import mock, molit
from ..trace import Tracer


def market_agent(task: WorkerTask) -> dict:
    zone = task["zone"]
    t = Tracer("Market")
    for dong in zone["market_dongs"]:
        mock.register_dong(zone["lawd_cd"], dong, zone.get("mock_market"))

    attempts, small, got = [], [], {"sources": {}, "errors": [], "deals": []}
    months, max_area = LOOP_A_STEPS[0]
    for i, (months, max_area) in enumerate(LOOP_A_STEPS):
        got = molit.collect(zone["lawd_cd"], zone["market_dongs"], months)
        small = [
            d
            for d in got["deals"]
            if d["monthly_krw"] > 0 and 0 < d["area_m2"] <= max_area and d["deposit_krw"] <= MAX_DEPOSIT_KRW
        ]
        attempts.append({"months": months, "max_area_m2": max_area, "n": len(small)})
        if len(small) >= MIN_SAMPLES:
            break
        if i + 1 < len(LOOP_A_STEPS):
            nxt_m, nxt_a = LOOP_A_STEPS[i + 1]
            change = f"기간 {months}→{nxt_m}개월" if nxt_m != months else f"면적 ≤{max_area:.0f}→≤{nxt_a:.0f}㎡"
            t(
                f"[Loop A] {zone['name']}: 소형 월세 표본 {len(small)}건 < {MIN_SAMPLES}건 → {change}로 확장 재조회",
                "reflect",
                zone_id=zone["zone_id"],
            )

    jeonse = sum(1 for d in got["deals"] if d["monthly_krw"] == 0)
    dist = rent_distribution(small)
    if got["errors"]:
        t(f"{zone['name']}: API 오류 {len(got['errors'])}건 (예: {got['errors'][0]})", "warn")
    if dist["n"] == 0:
        t(f"{zone['name']}: 확장 후에도 실거래 표본 0건 — 시세 산출 불가", "warn", zone_id=zone["zone_id"])
    else:
        low = " (표본 부족, 신뢰도 낮음)" if dist["n"] < MIN_SAMPLES else ""
        t(
            f"{zone['name']}({'·'.join(zone['market_dongs'])}): 최근 {months}개월 ≤{max_area:.0f}㎡ 월세"
            f"(보증금 ≤{MAX_DEPOSIT_KRW // 10_000_000}천만) {dist['n']}건 "
            f"→ 환산월세 중앙값 {fmt_man(dist['median'])} (IQR {fmt_man(dist['p25'])}~{fmt_man(dist['p75'])}){low}",
            "tool",
            zone_id=zone["zone_id"],
            sources=got["sources"],
        )
    return {
        "market_data": {
            zone["zone_id"]: {
                "distribution": dist,
                "window_months": months,
                "max_area_m2": max_area,
                "loop_a": attempts,
                "excluded_jeonse": jeonse,
                "sources": got["sources"],
                "errors": got["errors"][:3],
            }
        },
        "execution_trace": t.events,
    }
