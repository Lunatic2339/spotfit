"""Node 5: Trade-off Synthesizer.

Top 3 from the chosen track (filled with the closest near-misses if fewer pass),
deterministic trade-off sentences, then an optional LLM narrative that must pass
a numeric guardrail: every number it writes has to appear in the computed facts
(one rewrite on failure, template text after that).
"""

from __future__ import annotations

import json
from urllib.parse import quote

from ..llm import chat, unknown_numbers
from ..prompts import REPORT_RETRY, REPORT_SYSTEM
from ..scoring import AXES, AXIS_LABEL, fmt_man, gap_size, place_status, tradeoff
from ..state import SpotFitState
from ..trace import Tracer


# ---------------------------------------------------------------------------
# Korean particles
# ---------------------------------------------------------------------------
def _has_batchim(word: str) -> bool | None:
    for ch in reversed(word.strip()):
        if "가" <= ch <= "힣":
            return (ord(ch) - 0xAC00) % 28 != 0
        if ch.isalnum():
            return None
    return None


def josa(word: str, pair: str) -> str:
    """josa('흑석역', '은는') -> '흑석역은'"""
    b = _has_batchim(word)
    if b is None:
        return f"{word}{pair[0]}({pair[1]})"
    return word + (pair[0] if b else pair[1])


# ---------------------------------------------------------------------------
def listing_links(m: dict) -> dict:
    lat, lng, name = m["lat"], m["lng"], m["name"]
    return {
        "카카오맵": f"https://map.kakao.com/link/map/{quote(name)},{lat},{lng}",
        "네이버 부동산": f"https://m.land.naver.com/map/{lat}:{lng}:16/OR:OPST/B2",
        "다방": f"https://www.dabangapp.com/map/onetwo?m_lat={lat}&m_lng={lng}&m_zoom=16",
    }


def pros_cons(m: dict, pool: list[dict], required: list[dict] | None = None) -> tuple[list[str], list[str]]:
    avg = {a: sum((z["scores"][a] or 0) for z in pool) / len(pool) for a in AXES}
    diffs = sorted(
        ((a, (m["scores"][a] or 0) - avg[a]) for a in AXES if m["scores"][a] is not None),
        key=lambda kv: -kv[1],
    )
    pros = [f"{AXIS_LABEL[a]} 우수 ({m['scores'][a]:.0f}점)" for a, d in diffs[:2] if d > 3]
    cons = [f"{AXIS_LABEL[a]} 약함 ({m['scores'][a]:.0f}점)" for a, d in diffs[::-1][:2] if d < -3]
    if m["commute_mode"] == "walk":
        pros.append("도보 통학으로 교통비 0원")
    if m["noise_weighted"] >= 6:
        cons.append(f"150m 내 유흥·소음 시설 {sum(m['noise_counts'].values())}곳")
    for st in place_status(m, required or []):
        if st["ok"]:
            pros.append(f"{st['keyword']} {st['nearest_m']}m")
        else:
            cons.append(f"{st['keyword']} {st['max_m']}m 내 없음")
    return pros, cons


def pair_sentence(a: dict, b: dict) -> str:
    d = tradeoff(a, b)
    eff, hrs = d["effective_diff"], d["hours_diff"]
    money = f"실질 월 주거비가 {fmt_man(abs(eff))} {'저렴' if eff < 0 else '비싸'}"
    if abs(hrs) < 0.5:
        time = "월 통학 시간은 비슷합니다"
    else:
        time = f"월 통학 시간이 {abs(hrs):.1f}시간 {'더 걸립니다' if hrs > 0 else '덜 걸립니다'}"
    joint = "지만" if abs(hrs) >= 0.5 and (eff < 0) == (hrs > 0) else "고"
    if abs(eff) < 5000:
        return f"{josa(a['name'], '은는')} {josa(b['name'], '과와')} 실질 월 주거비가 비슷하고, {time}."
    return f"{josa(a['name'], '은는')} {b['name']}보다 {money}{'하' if eff < 0 else ''}{joint}, {time}."


def reversal_sentences(recs: list[dict]) -> list[str]:
    """Rent looks higher but the real monthly cost is lower (walking / cheaper fare)."""
    out = []
    for a in recs:
        for b in recs:
            if a is b or a["rent_median"] is None or b["rent_median"] is None:
                continue
            d = tradeoff(a, b)
            if d["rent_diff"] > 0 and d["effective_diff"] < 0:
                out.append(
                    f"{josa(a['name'], '은는')} 환산월세만 보면 {b['name']}보다 {fmt_man(d['rent_diff'])} 비싸 보이지만, "
                    f"월 교통비를 {fmt_man(-d['commute_cost_diff'])} 아껴 실질 지출은 오히려 {fmt_man(-d['effective_diff'])} 더 저렴합니다."
                )
    return out


def relaxation_text(rs: dict, results: dict, tracks: dict) -> str:
    base = results.get("base", {"passed": [], "evaluated": 0})
    bc = rs["base_constraints"]
    head = (
        f"원래 조건(환산월세 ≤{fmt_man(bc['max_budget_krw'])}, 통학 ≤{bc['max_commute_min']}분"
        + (f", 정숙성 ≥{bc['min_quietness']}" if bc.get("min_quietness") else "")
        + "".join(f", {r['keyword']} {r['max_m']}m 이내" for r in bc.get("required_places") or [])
        + f")을 모두 만족한 구역은 {len(base['passed'])}/{base['evaluated']}곳이었습니다."
    )
    chosen = tracks.get(rs.get("chosen_track") or "base")
    if not chosen or chosen["id"] == "base":
        return head
    n = len(results[chosen["id"]]["passed"])
    return f"{head} Critic이 탈락 사유를 진단해 완화 트랙을 비교했고, '{chosen['label']}' 트랙을 채택해 {n}곳이 조건을 통과했습니다."


def build_facts(recs: list[dict], sentences: list[str], relax: str) -> str:
    rows = []
    for r in recs:
        rows.append(
            {
                "순위": r["rank"],
                "구역": r["name"],
                "하드 조건 충족": r["meets_constraints"],
                "미충족 사유": [x["text"] for x in r["fail_reasons"]],
                "종합 점수": f"{r['composite']:.1f}점",
                "환산월세 중앙값": fmt_man(r["rent_median"]),
                "월 통학 교통비": fmt_man(r["commute_cost"]["cost_krw"]),
                "실질 월 주거비(환산월세+월 교통비)": fmt_man(r["effective_cost"]),
                "편도 통학 시간": f"{r['commute_min']}분",
                "한 달 총 통학 시간": f"{r['commute_hours_month']:.1f}시간",
                "필수 장소 최근접 거리": {
                    s["keyword"]: (f"{s['nearest_m']}m" if s["nearest_m"] is not None else "없음")
                    for s in r["required_status"]
                },
                "장점": r["pros"],
                "단점": r["cons"],
            }
        )
    return json.dumps(
        {"추천 구역": rows, "트레이드오프 문장": sentences, "조건 완화 경과": relax}, ensure_ascii=False, indent=1
    )


def llm_narrative(facts: str, t: Tracer) -> tuple[str | None, str]:
    llm = chat("large")
    if llm is None:
        return None, "template"
    messages = [("system", REPORT_SYSTEM), ("human", f"FACTS:\n{facts}")]
    for attempt in range(2):
        try:
            text = llm.invoke(messages).content.strip()
        except Exception as exc:
            t(f"LLM 리포트 생성 실패({type(exc).__name__}) → 템플릿 리포트 사용", "warn")
            return None, "template"
        bad = unknown_numbers(text, facts)
        if not bad:
            t(f"수치 가드레일 통과: LLM 문장의 숫자가 모두 계산값과 일치 (시도 {attempt + 1})", "reflect")
            return text, "llm"
        t(f"수치 가드레일: 계산값에 없는 숫자 {bad[:4]} 발견 → 재작성 요청", "reflect")
        messages += [("ai", text), ("human", REPORT_RETRY.format(bad=bad))]
    t("가드레일 2회 실패 → 결정론적 템플릿 리포트로 대체", "warn")
    return None, "template"


def synthesizer_node(state: SpotFitState) -> dict:
    t = Tracer("Synthesizer")
    rs, results, evals = state["relaxation_state"], state["track_results"], state["zone_evaluations"]
    tracks = {tr["id"]: tr for tr in rs["tracks"]}
    chosen = tracks[rs.get("chosen_track") or "base"]
    res = results[chosen["id"]]

    picks = [(evals[z], []) for z in res["passed"][:3]]
    if len(picks) < 3:
        near = sorted(
            res["failed"].items(),
            key=lambda kv: (gap_size(kv[1], chosen["constraints"]), -evals[kv[0]]["composite"]),
        )
        picks += [(evals[z], reasons) for z, reasons in near[: 3 - len(picks)]]
        if near:
            t(f"통과 구역 {len(res['passed'])}곳 → 조건 근접 구역 {min(len(near), 3 - len(res['passed']))}곳으로 Top 3 보충", "warn")

    pool = list(evals.values())
    required = chosen["constraints"].get("required_places") or []
    recs = []
    for rank, (m, reasons) in enumerate(picks, start=1):
        pros, cons = pros_cons(m, pool, required)
        recs.append(
            {
                **m,
                "rank": rank,
                "meets_constraints": not reasons,
                "fail_reasons": reasons,
                "required_status": place_status(m, required),
                "pros": pros,
                "cons": cons,
                "links": listing_links(m),
            }
        )

    sentences = [pair_sentence(recs[0], r) for r in recs[1:]] if recs else []
    sentences += reversal_sentences(recs)[:2]
    relax = relaxation_text(rs, results, tracks)
    template = " ".join(
        [f"{josa(recs[0]['name'], '이가')} 종합 {recs[0]['composite']:.1f}점으로 1위입니다." if recs else "", relax, *sentences]
    ).strip()

    facts = build_facts(recs, sentences, relax)
    narrative, method = llm_narrative(facts, t)
    t(
        "Top 3 확정: " + " > ".join(f"{r['rank']}위 {r['name']}({r['composite']:.1f})" for r in recs),
        "result",
    )
    for s in sentences:
        t(s, "result")
    return {
        "top3_recommendations": recs,
        "report": {
            "summary": template,
            "narrative": narrative or template,
            "narrative_method": method,
            "tradeoffs": sentences,
            "relaxation": relax,
            "chosen_track": chosen,
            "facts": facts,
        },
        "execution_trace": t.events,
    }
