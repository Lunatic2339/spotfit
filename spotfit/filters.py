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
plus "source": where it came from (입력 / AI 해석 / 둘러보기 입력 / 데모 ...) and, when typed, "text".
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

from .agents.critic import diagnose, diagnosis_text
from typing import Literal

from pydantic import BaseModel, Field

from .agents.planner import NOT_PLACES, RULES, _distance_m, generic_places
from .llm import chat, numbers_in
from .config import (
    BUDGET_RELAX_KRW,
    COMMUTE_RELAX_MIN,
    DYNAMIC_FETCH_M,
    MIN_PASSED_ZONES,
    MIN_RELIABLE_SAMPLES,
    PLACE_KEYWORDS,
    PLACE_MAX_M,
    PLACE_RELAX_M,
    PLACE_SUFFIXES,
    REQUIRED_PLACE_M,
    WALK_M_PER_MIN,
    QUIET_RELAX_PTS,
    RADIUS_M,
    settings,
)
from .scoring import fmt_man
from .tools import kakao

QUIET_DEFAULT = 55  # the floor the planner's rules give a noise-sensitive student
QUIET_WORDS = ("조용", "소음", "시끄", "예민", "잠귀", "층간", "숙면", "정숙")
PLACE_TRIGGERS = [(trig, kw) for triggers, _, kws, _ in RULES for kw in kws for trig in triggers]
SEGMENT_SPLIT = re.compile(r"[,!?\n/;]|(?<!\d)\.|\.(?!\d)|\s그리고\s")  # "1.5km" stays one clause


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


def place_name(segment: str) -> str:
    """A line that is only a place name ("다이소", "대형마트", "올리브영") asks for that place
    nearby: the Kakao keyword, or "" when it is not one. Known names, or one word with a
    place-like ending; anything else is left to the LLM fallback."""
    if re.search(r"\d", segment):
        return ""
    word = re.sub(r"[^가-힣a-z0-9]", "", segment.lower())
    if not 2 <= len(word) <= 12 or word in NOT_PLACES or any(w in word for w in QUIET_WORDS):
        return ""
    if any(k in word for k in LISTING_ONLY):
        return ""
    known = {k.lower(): k for k in PLACE_KEYWORDS}
    if word in known:
        return known[word]
    return word if len(segment.split()) == 1 and word.endswith(PLACE_SUFFIXES) else ""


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
        if not places and "역세권" in seg:  # 역세권 = a subway station within walking distance
            places = ["지하철역"]
            seg = seg if re.search(r"\d+\s*(분|m|km)", seg) else seg + " 10분"
        if not places:  # any other place: "대형마트 도보 20분", "다이소 걸어서 10분"
            places = generic_places(seg.replace(commute.group(0), " ") if commute else seg)
        if not places and not commute and not budget and place_name(seg):  # just "다이소"
            places = [place_name(seg)]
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


# ---------------------------------------------------------------------------
# Wording the rules don't cover: LLM fallback + honest "can't check that"
# ---------------------------------------------------------------------------
# Listing-level wishes: no area-level data source answers them (매물마다 다름)
LISTING_ONLY = {
    "반려": "반려동물 가능 여부", "애완": "반려동물 가능 여부", "강아지": "반려동물 가능 여부", "고양이": "반려동물 가능 여부",
    "신축": "건물 연식", "채광": "채광", "남향": "방향", "엘리베이터": "엘리베이터", "주차": "주차",
    "풀옵션": "옵션", "옵션": "옵션", "복층": "구조", "베란다": "구조", "관리비": "관리비", "방음": "방음",
    "벌레": "건물 상태", "곰팡이": "건물 상태", "수압": "건물 상태", "치안": "치안", "cctv": "치안",
}


class _LLMCondition(BaseModel):
    kind: Literal["budget", "commute", "quiet", "place", "unsupported"]
    number: float = Field(description="budget: 만 원, commute: 분, quiet: 0-100, place: 도보 분. 말하지 않았으면 0")
    meters: int = Field(description="place 거리가 m/km로 주어졌으면 m, 아니면 0")
    keyword: str = Field(description="place: 카카오맵 검색어 (대형마트, 이마트, 버스정류장, 편의점 ...). 그 외 빈 문자열")
    reason: str = Field(description="unsupported: 왜 확인할 수 없는지 한국어 한 문장. 그 외 빈 문자열")


class _LLMConditions(BaseModel):
    conditions: list[_LLMCondition]


INTERPRET_SYSTEM = """대학생이 자취할 동네의 조건을 한 줄로 입력했다. 아래 다섯 종류로만 옮겨라.
- budget: 환산월세(보증금 포함 월 주거비) 상한, number는 만 원 단위
- commute: 학교까지 편도 통학 시간 상한, number는 분
- quiet: 밤에 조용한 동네(주변 술집·노래방이 적은 곳), number는 0~100 기준 점수, 말하지 않았으면 0
- place: 집 근처에 있어야 하는 장소. keyword는 카카오맵에서 검색할 짧은 한국어 장소명, number는 도보 분, meters는 m(말하지 않았으면 0)
- unsupported: 매물 하나하나의 정보(반려동물, 신축, 채광, 옵션, 주차, 엘리베이터, 관리비 등)처럼 동네 단위 데이터로 확인할 수 없는 요구. reason에 이유 한 문장('~요'체)
장소는 카카오맵으로 확인할 수 있으니 unsupported가 아니다: 역세권 → place 지하철역, 버스 타기 편한 곳 → place 버스정류장,
마트 → place 대형마트. 한 요구를 place와 unsupported로 동시에 내지 않는다.
입력에 없는 숫자는 지어내지 말고 0으로 둔다. 조건이 아닌 말은 버린다."""


def unsupported_rules(text: str) -> list[str]:
    low = (text or "").lower()
    found = list(dict.fromkeys(v for k, v in LISTING_ONLY.items() if k in low))
    return [f"{what}: 매물마다 달라 생활권 데이터로는 확인할 수 없어요" for what in found]


def _from_llm(c: _LLMCondition, said: set[float]) -> dict | None:
    """The LLM picks the kind of condition; its numbers count only if the student typed them."""
    if c.kind == "budget" and 10 <= c.number <= 300 and round(c.number, 2) in said:
        return {"type": "budget", "value": int(round(c.number * 10_000))}
    if c.kind == "commute" and 5 <= c.number <= 120 and round(c.number, 2) in said:
        return {"type": "commute", "value": int(c.number)}
    if c.kind == "quiet":
        value = int(c.number) if 1 <= c.number <= 100 and round(c.number, 2) in said else QUIET_DEFAULT
        return {"type": "quiet", "value": value}
    if c.kind == "place":
        kw = re.sub(r"[^가-힣A-Za-z0-9 ]", "", c.keyword or "").strip()
        if not (1 < len(kw) <= 12):
            return None
        if c.meters and round(float(c.meters), 2) in said:
            meters = c.meters
        elif c.number > 0 and round(c.number, 2) in said:
            meters = c.number * WALK_M_PER_MIN
        else:
            meters = REQUIRED_PLACE_M
        return {"type": "place", "keyword": kw, "max_m": int(max(100, min(PLACE_MAX_M, meters)))}
    return None


def interpret(text: str, extra_keywords: list[str] = ()) -> dict:
    """Rules first; only when they find nothing does the LLM translate the line.
    Every condition is then checked against real data like any other, so the LLM
    picks the condition, never the result. Returns
    {"conditions": [...], "unsupported": [messages], "method": "rules" | "llm" | "none"}."""
    conds = parse(text, extra_keywords)
    unsupported = unsupported_rules(text)
    if conds:
        return {"conditions": conds, "unsupported": unsupported, "method": "rules"}
    llm = chat("small")
    if llm is None:
        return {"conditions": [], "unsupported": unsupported, "method": "none"}
    try:
        out: _LLMConditions = llm.with_structured_output(_LLMConditions).invoke(
            [("system", INTERPRET_SYSTEM), ("human", text)]
        )
    except Exception:
        return {"conditions": [], "unsupported": unsupported, "method": "none"}
    said = numbers_in(text)
    conds = []
    for c in out.conditions:
        cond = _from_llm(c, said)
        if cond:
            conds = [d for d in conds if not same_slot(d, cond)] + [{**cond, "text": text.strip()}]
    if not conds and not unsupported:  # the LLM's "can't check" only when it found nothing to check
        unsupported = [c.reason.strip() for c in out.conditions if c.kind == "unsupported" and c.reason][:1]
    return {"conditions": conds, "unsupported": unsupported, "method": "llm" if conds else "none"}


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
    entry = m.get("places", {}).get(c["keyword"]) or {}
    nearest = entry.get("nearest_m")
    if nearest is not None and nearest <= c["max_m"]:
        return None
    where = f"최근접 {nearest}m" if nearest is not None else f"{entry.get('radius', DYNAMIC_FETCH_M)}m 내 없음"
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
    if c["max_m"] >= PLACE_MAX_M:
        return None
    return {**c, "max_m": min(PLACE_MAX_M, c["max_m"] + PLACE_RELAX_M)}, f"{c['keyword']} 반경 +{PLACE_RELAX_M}m"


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
def fetch_radius(max_m: int) -> int:
    """Search wide enough for the condition and one critic step beyond it."""
    return int(min(PLACE_MAX_M, max(DYNAMIC_FETCH_M, max_m + PLACE_RELAX_M)))


def ensure_places(metrics: dict[str, dict], conditions: list[dict]) -> dict[str, list[str]]:
    """Kakao keyword search for place conditions the browse run did not cover, or
    covered with too small a radius ("대형마트 도보 20분" needs 1,500 m, browsing fetched 800 m).
    Always searched at PLACE_MAX_M, nearest first, so one cached search per zone and
    keyword answers any distance the student types later.
    Updates metrics in place (same shape as the commercial worker's dynamic entry).

    Returns {"fetched": keywords searched, "missing": keywords with no real data (an
    offline cache miss or a failed call)}. Missing keywords are not filled with synthetic
    places: the caller drops those conditions and says why."""
    need: dict[str, int] = {}
    for c in conditions:
        if c["type"] == "place":
            need[c["keyword"]] = max(need.get(c["keyword"], 0), fetch_radius(c["max_m"]))
    todo = sorted(
        kw
        for kw, radius in need.items()
        if any((m.get("places", {}).get(kw) or {}).get("radius", DYNAMIC_FETCH_M if kw in m.get("places", {}) else 0) < radius
               for m in metrics.values())
    )
    if not todo:
        return {"fetched": [], "missing": []}
    jobs = [(zid, kw) for zid in metrics for kw in todo]

    def run(job):
        m = metrics[job[0]]
        return kakao.search_keyword(job[1], m["lat"], m["lng"], PLACE_MAX_M)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, jobs))
    fake_ok = settings.data_mode == "mock"
    missing = sorted({kw for (_zid, kw), (_p, source, _e) in zip(jobs, results) if source == "synthetic" and not fake_ok})
    for (zid, kw), (payload, _source, _error) in zip(jobs, results):
        if kw in missing:
            continue
        places = [p for p in (payload or {}).get("places", []) if p.get("distance_m") is not None]
        metrics[zid].setdefault("places", {})[kw] = {
            "count": sum(p["distance_m"] <= RADIUS_M["dynamic"] for p in places),
            "count_wide": (payload or {}).get("total_count", 0),
            "nearest_m": min((p["distance_m"] for p in places), default=None),
            "radius": PLACE_MAX_M,
            "places": [{k: p.get(k) for k in ("id", "name", "lat", "lng", "distance_m", "url")} for p in places],
        }
    return {"fetched": [kw for kw in todo if kw not in missing], "missing": missing}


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
