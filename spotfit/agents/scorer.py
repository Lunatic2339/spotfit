"""Node 3: Deterministic Scoring & Filter (pure Python, no LLM)."""

from __future__ import annotations

from ..scoring import check_constraints, fmt_man, zone_metrics
from ..state import SpotFitState
from ..trace import Tracer


def scorer_node(state: SpotFitState) -> dict:
    t = Tracer("Scorer")
    profile = state["user_profile"]
    evals = dict(state.get("zone_evaluations") or {})
    market, commute, commercial = state.get("market_data", {}), state.get("commute_data", {}), state.get("commercial_data", {})

    fresh = []
    for zone in state["candidate_zones"]:
        zid = zone["zone_id"]
        if zid in evals or not (zid in market and zid in commute and zid in commercial):
            continue
        evals[zid] = zone_metrics(zone, market[zid], commute[zid], commercial[zid], profile)
        fresh.append(evals[zid])
    if fresh:
        t(
            f"{len(fresh)}개 구역 결정론적 계산 완료 — 환산월세 분포·월 교통비·실질 월 주거비·6축 점수 (Python 툴, LLM 미사용)",
            "tool",
        )
        for m in sorted(fresh, key=lambda m: -m["composite"]):
            cc = m["commute_cost"]
            t(
                f"{m['name']}: 실질 월 주거비 {fmt_man(m['effective_cost'])} = 환산월세 {fmt_man(m['rent_median'])} "
                f"+ 교통비 {fmt_man(cc['cost_krw'])}{' (기후동행카드 상한)' if cc['capped'] else ''} · "
                f"정숙성 {m['scores']['quietness']:.0f} · 종합 {m['composite']:.1f}점",
                "result",
                zone_id=m["zone_id"],
            )

    rs = state["relaxation_state"]
    results = dict(state.get("track_results") or {})
    for track in rs["tracks"]:
        if track["round"] != rs["round"]:
            continue
        passed, failed = [], {}
        for zid in track["zone_ids"]:
            if zid not in evals:
                continue
            reasons = check_constraints(evals[zid], track["constraints"])
            if reasons:
                failed[zid] = reasons
            else:
                passed.append(zid)
        passed.sort(key=lambda z: -evals[z]["composite"])
        results[track["id"]] = {"passed": passed, "failed": failed, "evaluated": len(passed) + len(failed)}
        c = track["constraints"]
        t(
            f"[{track['label']}] 하드 조건(환산월세 ≤{fmt_man(c['max_budget_krw'])}, 통학 ≤{c['max_commute_min']}분"
            + (f", 정숙성 ≥{c['min_quietness']}" if c.get("min_quietness") else "")
            + "".join(f", {r['keyword']} ≤{r['max_m']}m" for r in c.get("required_places") or [])
            + f") 통과 {len(passed)}/{len(passed) + len(failed)}곳",
            "result",
        )
    return {"zone_evaluations": evals, "track_results": results, "execution_trace": t.events}
