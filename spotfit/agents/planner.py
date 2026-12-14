"""Node 1: Profile & Candidate Planner.

1. School -> coordinates (zone pool, refined with Kakao when a key is set)
2. Free-text lifestyle -> weights, dynamic Kakao keywords, required places
   ("헬스장 필수", "도보 5분 안에 코인빨래방"), quietness constraint
   (LLM structured output; rule-based fallback when the LLM is off)
3. Overrides from browse mode (liked zones -> weights, quietness, seed zones)
4. Candidate planning: tier-1 zones (+ liked zones) now, tier-2 kept for Loop B
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .. import zones
from ..config import DYNAMIC_FETCH_M, PLACE_MAX_M, REQUIRED_PLACE_M, WALK_M_PER_MIN, settings
from ..explore import BASE_WEIGHTS
from ..llm import chat
from ..prompts import PROFILE_SYSTEM
from ..scoring import AXIS_LABEL, normalize_weights
from ..state import SpotFitState
from ..tools import kakao
from ..tools.odsay import haversine_m
from ..trace import Tracer

# (trigger words, weight bumps, dynamic keywords, noise sensitive)
RULES = [
    (("조용", "소음", "예민", "시끄", "잠귀", "층간", "숙면", "잠을"), {"quietness": 0.20}, [], True),
    (("헬스", "운동", "pt", "웨이트", "gym", "크로스핏"), {"dynamic": 0.10}, ["헬스장"], False),
    (("필라테스", "요가"), {"dynamic": 0.05}, ["필라테스"], False),
    (("카공", "스터디", "공부", "시험", "고시"), {"food_study": 0.10}, ["스터디카페"], False),
    (("빨래", "세탁"), {"convenience": 0.05}, ["코인빨래방"], False),
    (("산책", "공원", "러닝", "조깅", "달리기", "한강"), {"dynamic": 0.05}, ["공원"], False),
    (("도서관",), {"dynamic": 0.05}, ["도서관"], False),
    (("수영",), {"dynamic": 0.05}, ["수영장"], False),
    (("저렴", "아껴", "가성비", "알바", "돈이", "돈을", "생활비"), {"cost": 0.15}, [], False),
    (("통학", "늦잠", "1교시", "가까운 곳", "등교"), {"commute": 0.10}, [], False),
    (("맛집", "배달", "식당", "밥집"), {"food_study": 0.05}, [], False),
    (("편의점", "마트", "병원", "약국", "다이소"), {"convenience": 0.10}, [], False),
    (("술자리", "번화가", "회식", "놀러", "술 좋아"), {"quietness": -0.10, "food_study": 0.05}, [], False),
]
REQUIRED_WORDS = ("필수", "꼭", "반드시", "있어야", "가까워야", "가까웠", "가까이", "필요", "이내", "안에")
NOISE_WORDS = ("술집", "호프", "노래방", "PC방", "모텔")
MAX_KEYWORDS = 3


class RequiredPlace(BaseModel):
    keyword: str = Field(description="Kakao keyword of a place the student says they need, e.g. 헬스장")
    max_walk_min: int = Field(description="walking minutes the student allows, 0 if not stated")


class LifestyleParse(BaseModel):
    noise_sensitive: bool
    min_quietness: int
    cost: float
    commute: float
    quietness: float
    convenience: float
    food_study: float
    dynamic: float
    dynamic_keywords: list[str] = Field(description="0-3 Korean Kakao Map place keywords")
    required_places: list[RequiredPlace] = Field(description="places stated as must-have (필수/꼭/반드시/N분 이내)")
    rationale: str


def _clause_after(low: str, i: int) -> str:
    """Text from i to the end of its clause (stops at punctuation, max 24 chars)."""
    cut = min([j for j in (low.find(p, i) for p in ".,!?\n") if j >= 0] + [i + 24])
    return low[i:cut]


def _distance_m(clause: str) -> int:
    walk = re.search(r"(\d+)\s*분", clause)
    meters = re.search(r"(\d+)\s*m", clause)
    km = re.search(r"(\d+(?:\.\d+)?)\s*km", clause)
    if km:
        value = float(km.group(1)) * 1000
    elif meters:
        value = int(meters.group(1))
    elif walk:
        value = int(walk.group(1)) * WALK_M_PER_MIN
    else:
        value = REQUIRED_PLACE_M
    return int(max(100, min(PLACE_MAX_M, value)))


# A place the RULES don't know ("대형마트 도보 20분", "다이소 걸어서 10분", "스타벅스 근처 필수"):
# the first noun of a clause that states a distance or a need becomes a Kakao keyword.
PLACE_MARKERS = ("도보", "걸어서", "걸어", "근처", "가까", "이내", "안에", "필수", "꼭", "반드시", "있어야")
NOT_PLACES = {
    "도보", "걸어서", "걸어", "근처", "이내", "안에", "필수", "꼭", "반드시", "있어야", "있는", "있으면", "곳", "데",
    "거리", "정도", "까지", "내", "분", "필요", "필요해요", "예산", "월세", "보증금", "통학", "학교", "등교", "편도",
    "캠퍼스", "조용한", "조용", "밤에", "정숙", "이하", "최대", "최소", "집", "방", "자취방", "원룸", "동네", "주변",
}
JOSA = re.compile(r"(에서|까지|이랑|랑|은|는|이|가|을|를|도|와|과|에)$")


def generic_places(clause: str) -> list[str]:
    """['대형마트'] for '대형마트 도보 20분'; [] when the clause states no distance or need."""
    low = (clause or "").lower()
    if not any(mk in low for mk in PLACE_MARKERS) and not re.search(r"\d+\s*(분|m|km)", low):
        return []
    for tok in re.sub(r"\d+(?:\.\d+)?\s*(분|m|km|미터)?", " ", low).split():
        tok = re.sub(r"[^가-힣a-z0-9]", "", tok)
        if len(tok) > 2:
            tok = JOSA.sub("", tok)
        if len(tok) < 2 or tok in NOT_PLACES or tok in NOISE_WORDS or tok.startswith(("가까", "있어", "좋겠", "필요")):
            continue
        return [tok]
    return []


PLACE_RULE_TRIGGERS = [t for triggers, _, kws, _ in RULES if kws for t in triggers]


def generic_required(text: str) -> list[dict]:
    """Required places stated in clauses that no place RULE covers."""
    out = []
    for clause in re.split(r"[,!?\n/;]|(?<!\d)\.|\.(?!\d)|\s그리고\s", (text or "").lower()):
        if any(t in clause for t in PLACE_RULE_TRIGGERS):
            continue
        out += [{"keyword": kw, "max_m": _distance_m(clause)} for kw in generic_places(clause)]
    return out


def parse_required(text: str, keywords: list[str]) -> list[dict]:
    low = (text or "").lower()
    out = []
    for triggers, _, kws, _ in RULES:
        for kw in kws:
            if kw not in keywords:
                continue
            for trig in triggers:
                i = low.find(trig)
                if i < 0:
                    continue
                clause = _clause_after(low, i)
                before = low[max(0, i - 4) : i]
                if any(w in clause for w in REQUIRED_WORDS) or any(w in before for w in ("꼭", "반드시")):
                    out.append({"keyword": kw, "max_m": _distance_m(clause)})
                    break
    return out


def parse_rules(text: str) -> dict:
    low = (text or "").lower()
    weights, keywords, noise = dict(BASE_WEIGHTS), [], False
    for triggers, bumps, kws, is_noise in RULES:
        if any(t in low for t in triggers):
            for k, v in bumps.items():
                weights[k] = max(0.02, weights[k] + v)
            keywords += [k for k in kws if k not in keywords]
            noise = noise or is_noise
    generic = generic_required(text)
    keywords = [*keywords[:MAX_KEYWORDS], *(g["keyword"] for g in generic if g["keyword"] not in keywords)]
    if keywords:
        weights["dynamic"] = max(weights["dynamic"], BASE_WEIGHTS["dynamic"])
    else:
        weights["dynamic"] = 0.0
    return {
        "noise_sensitive": noise,
        "min_quietness": 55 if noise else 0,
        "weights": normalize_weights(weights),
        "dynamic_keywords": keywords,
        "required_places": parse_required(text, keywords) + generic,
        "rationale": "규칙 기반 키워드 매칭",
        "method": "rules",
    }


def _clean_keywords(words: list[str]) -> list[str]:
    out = []
    for w in words:
        w = re.sub(r"[^가-힣A-Za-z0-9 ]", "", w or "").strip()
        if 1 < len(w) <= 10 and w not in out and w not in NOISE_WORDS:
            out.append(w)
    return out[:MAX_KEYWORDS]


def parse_lifestyle(text: str) -> dict:
    rules = parse_rules(text)
    llm = chat("small")
    if llm is None or not (text or "").strip():
        return rules
    try:
        out: LifestyleParse = llm.with_structured_output(LifestyleParse).invoke(
            [("system", PROFILE_SYSTEM), ("human", text)]
        )
    except Exception as exc:
        rules["rationale"] += f" (LLM 실패: {type(exc).__name__})"
        return rules
    keywords = _clean_keywords(out.dynamic_keywords) or rules["dynamic_keywords"]
    required = []
    for rp in out.required_places:
        kw = _clean_keywords([rp.keyword])
        if not kw:
            continue
        if kw[0] not in keywords and len(keywords) < MAX_KEYWORDS + 1:
            keywords.append(kw[0])
        meters = rp.max_walk_min * WALK_M_PER_MIN if rp.max_walk_min > 0 else REQUIRED_PLACE_M
        required.append({"keyword": kw[0], "max_m": int(max(100, min(PLACE_MAX_M, meters)))})
    weights = {k: getattr(out, k) for k in BASE_WEIGHTS}
    if not keywords:
        weights["dynamic"] = 0.0
    noise = bool(out.noise_sensitive)
    return {
        "noise_sensitive": noise,
        "min_quietness": max(40, min(75, int(out.min_quietness))) if noise else 0,
        "weights": normalize_weights(weights),
        "dynamic_keywords": keywords,
        "required_places": required,
        "rationale": out.rationale,
        "method": f"llm:{settings.model_small}",
    }


def required_text(required: list[dict]) -> str:
    return ", ".join(f"{r['keyword']} {r['max_m']}m(도보 약 {round(r['max_m'] / WALK_M_PER_MIN)}분) 이내" for r in required)


def resolve_school(name: str, t: Tracer) -> tuple[dict, dict | None]:
    pool = zones.find_pool(name)
    school = dict(pool["school"]) if pool else {"name": name}
    query = school.get("anchor", name)
    if settings.kakao_key and settings.data_mode != "mock":
        hit, source, _ = kakao.geocode(query)
        if hit and ("lat" not in school or haversine_m(hit["lat"], hit["lng"], school["lat"], school["lng"]) < 1500):
            school.update(lat=round(hit["lat"], 6), lng=round(hit["lng"], 6), address=hit.get("address"))
            t(f"카카오 로컬 지오코딩: {school['name']} → ({school['lat']:.4f}, {school['lng']:.4f})", "tool", source=source)
    if "lat" not in school:
        raise ValueError(f"'{name}' 좌표를 찾지 못했습니다. KAKAO_REST_API_KEY를 설정하거나 data/zone_pools에 학교를 추가하세요.")
    if not any(e["level"] == "tool" for e in t.events):
        t(f"학교 좌표: {school['name']} ({school['lat']:.4f}, {school['lng']:.4f}) — zone pool", "info")
    return school, pool


def plan_zones(school: dict, pool: dict | None, t: Tracer, seed_ids=(), everything: bool = False):
    """Return (first-round zones, reserve zones, source text). Zones are refined live."""
    if pool:
        all_zones = [dict(z) for z in pool["zones"]]
        source = f"zone pool ({pool['_file']})"
    else:
        all_zones = zones.discover_zones(school)
        source = "카카오 지하철역(SW8) 반경 탐색"
    seed_ids = set(seed_ids or [])
    if everything:
        first, reserve = all_zones, []
    else:
        first = [z for z in all_zones if z.get("tier", 1) == 1 or z["zone_id"] in seed_ids]
        reserve = [z for z in all_zones if z not in first]
    refined = []
    for z in first:
        z, notes = zones.refine_zone(z, school)
        refined.append(z)
        for note in notes:
            t(note, "tool")
    if not refined:
        raise ValueError("후보 구역을 만들지 못했습니다.")
    return refined, reserve, source


def planner_node(state: SpotFitState) -> dict:
    t = Tracer("Planner")
    req = state["request"]
    school, pool = resolve_school(req["school_name"], t)

    parsed = parse_lifestyle(req.get("lifestyle_text", ""))
    kw = parsed["dynamic_keywords"]
    t(
        f"자연어 성향 → 동적 키워드 {kw} 추출, 소음 민감={'예' if parsed['noise_sensitive'] else '아니오'} "
        f"({'LLM 구조화 출력' if parsed['method'].startswith('llm') else '규칙 기반'})",
        "info",
        rationale=parsed["rationale"],
    )
    if parsed["required_places"]:
        t(f"필수 장소 조건(하드): {required_text(parsed['required_places'])} → 카카오 반경 검색으로 검증", "decision")
    extra = [k for k in req.get("default_keywords") or [] if k not in kw]
    if extra:
        # step ② search: keep comparing the places the student saw while browsing
        kw = parsed["dynamic_keywords"] = [*kw, *extra]
        t(f"둘러보기에서 본 장소도 함께 비교: {extra}", "info")
    if req.get("required_places_override") is not None:
        # structured conditions from step ②: no re-parsing of the words
        parsed["required_places"] = [dict(r) for r in req["required_places_override"]]
        kw = parsed["dynamic_keywords"] = [*kw, *(r["keyword"] for r in parsed["required_places"] if r["keyword"] not in kw)]
        if parsed["required_places"]:
            t(f"② 조건 걸기의 필수 장소 조건(하드): {required_text(parsed['required_places'])}", "decision")

    # Browse-mode overrides: what the student liked beats what the text implied
    if req.get("weights_override"):
        parsed["weights"] = normalize_weights(req["weights_override"])
    if req.get("min_quietness_override") is not None:
        parsed["min_quietness"] = int(req["min_quietness_override"])
        parsed["noise_sensitive"] = parsed["min_quietness"] > 0
    if req.get("preference_note"):
        t(f"둘러보기 찜 기반 선호 적용: {req['preference_note']}", "decision")

    top_w = sorted(parsed["weights"].items(), key=lambda kv: -kv[1])
    t("개인 가중치: " + ", ".join(f"{AXIS_LABEL[k]} {v:.2f}" for k, v in top_w if v > 0), "info")

    profile = {
        "school_name": school["name"],
        "school_coords": {"lat": school["lat"], "lng": school["lng"]},
        "commute_days_per_week": int(req["commute_days_per_week"]),
        "max_budget_converted_krw": int(req["max_budget_krw"]),
        "max_commute_min": int(req["max_commute_min"]),
        "min_quietness": parsed["min_quietness"],
        "noise_sensitive": parsed["noise_sensitive"],
        "lifestyle_text": req.get("lifestyle_text", ""),
        "weights": parsed["weights"],
        "dynamic_keywords": kw,
        "required_places": parsed["required_places"],
        "parse_method": parsed["method"],
    }
    constraints = {
        "max_budget_krw": profile["max_budget_converted_krw"],
        "max_commute_min": profile["max_commute_min"],
        "min_quietness": profile["min_quietness"],
        "required_places": parsed["required_places"],
    }

    seeds = req.get("seed_zone_ids") or []
    refined, reserve, source = plan_zones(school, pool, t, seed_ids=seeds)
    seeded = [z["name"] for z in refined if z["zone_id"] in seeds and z.get("tier", 1) != 1]
    if seeded:
        t(f"②에서 조건을 통과한 외곽 생활권 {', '.join(seeded)}을(를) 1차 후보에 추가", "info")
    t(
        f"1차 후보 {len(refined)}개 생활권 생성 ({source}): " + ", ".join(z["name"] for z in refined),
        "decision",
    )
    t(
        f"병렬 Fan-out: 워커 3종(Market·Commute·Commercial) × {len(refined)}구역 = {3 * len(refined)}개 작업 동시 실행",
        "info",
    )
    tracks = [
        {
            "id": "base",
            "label": "원래 조건",
            "round": 0,
            "constraints": constraints,
            "zone_ids": [z["zone_id"] for z in refined],
            "relaxations": [],
        }
    ]
    return {
        "school": school,
        "user_profile": profile,
        "candidate_zones": refined,
        "zone_reserve": reserve,
        "pending_zone_ids": [z["zone_id"] for z in refined],
        "relaxation_state": {
            "round": 0,
            "retry_count": 0,
            "base_constraints": constraints,
            "tracks": tracks,
            "applied_relaxations": [],
            "chosen_track": None,
        },
        "execution_trace": t.events,
    }
