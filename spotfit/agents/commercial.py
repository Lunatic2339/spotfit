"""Node 2C: Commercial Agent (Kakao Local radius search).

Fixed axes + the planner's dynamic keywords:
    convenience  400 m  편의점 CS2, 마트 MT1, 병원 HP8, 약국 PM9, 다이소, 세탁소
    food_study   400 m  음식점 FD6, 카페 CE7, 스터디카페
    noise        150 m  술집, 호프, 노래방, PC방, 모텔 (de-duplicated by place id)
    dynamic      800 m fetched (500 m scored)  e.g. 헬스장, 코인빨래방, 공원
                 places are kept with coordinates so the map can show them and a
                 required place ("헬스장 필수") can be checked and relaxed in Loop B
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..config import DYNAMIC_FETCH_M, PLACE_MAX_M, PLACE_RELAX_M, RADIUS_M
from ..scoring import NOISE_KEYWORDS
from ..state import WorkerTask
from ..tools import kakao
from ..trace import Tracer

CONVENIENCE = [("cat", "CS2"), ("cat", "MT1"), ("cat", "HP8"), ("cat", "PM9"), ("kw", "다이소"), ("kw", "세탁소")]
FOOD_STUDY = [("cat", "FD6"), ("cat", "CE7"), ("kw", "스터디카페")]
LABEL = {"CS2": "편의점", "MT1": "마트", "HP8": "병원", "PM9": "약국", "FD6": "음식점", "CE7": "카페"}


def _nearest(places: list[dict]) -> int | None:
    dists = [p["distance_m"] for p in places if p.get("distance_m") is not None]
    return min(dists) if dists else None


def commercial_agent(task: WorkerTask) -> dict:
    zone, profile = task["zone"], task["user_profile"]
    t = Tracer("Commercial")
    lat, lng, hint = zone["lat"], zone["lng"], zone.get("mock_poi")

    jobs = []
    for kind, key in CONVENIENCE:
        jobs.append(("convenience", key, kind, RADIUS_M["convenience"], False))
    for kind, key in FOOD_STUDY:
        jobs.append(("food_study", key, kind, RADIUS_M["food_study"], False))
    for key in NOISE_KEYWORDS:
        jobs.append(("noise", key, "kw", RADIUS_M["noise"], True))
    # a required place is searched as far as its condition plus one Loop B step ("대형마트 도보 20분")
    need = {r["keyword"]: r["max_m"] for r in profile.get("required_places", [])}
    for key in profile.get("dynamic_keywords", []):
        radius = int(min(PLACE_MAX_M, max(DYNAMIC_FETCH_M, need.get(key, 0) + PLACE_RELAX_M)))
        jobs.append(("dynamic", key, "kw", radius, False))

    def run(job):
        axis, key, kind, radius, all_pages = job
        if kind == "cat":
            return kakao.search_category(key, lat, lng, radius, hint)
        return kakao.search_keyword(key, lat, lng, radius, hint, all_pages=all_pages)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, jobs))

    out = {"convenience": {}, "food_study": {}, "dynamic": {}, "noise": {}, "noise_places": []}
    sources: dict[str, int] = {}
    errors = []
    seen_noise: set[str] = set()
    for (axis, key, _kind, radius, _all), (payload, source, error) in zip(jobs, results):
        sources[source] = sources.get(source, 0) + 1
        if error:
            errors.append(f"{key}: {error}")
        payload = payload or {"total_count": 0, "places": []}
        if axis == "noise":
            places = payload["places"]
            if len(places) >= payload["total_count"]:  # complete list -> de-duplicate
                fresh = [p for p in places if p["id"] not in seen_noise]
                seen_noise.update(p["id"] for p in fresh)
                out["noise"][key] = len(fresh)
                out["noise_places"] += [{**p, "keyword": key} for p in fresh]
            else:
                out["noise"][key] = payload["total_count"]
        elif axis == "dynamic":
            places = [p for p in payload["places"] if p.get("distance_m") is not None]
            inside = [p for p in places if p["distance_m"] <= RADIUS_M["dynamic"]]
            out["dynamic"][key] = {
                "count": len(inside),
                "count_wide": payload["total_count"],
                "nearest_m": _nearest(places),
                "radius": radius,
                "places": [{k: p.get(k) for k in ("id", "name", "lat", "lng", "distance_m", "url")} for p in places],
            }
        else:
            out[axis][key] = {"count": payload["total_count"], "nearest_m": _nearest(payload["places"])}

    if errors:
        t(f"{zone['name']}: 카카오 경고 {len(errors)}건 (예: {errors[0]})", "warn")
    noise_total = sum(out["noise"].values())
    noise_detail = ", ".join(f"{k} {v}" for k, v in out["noise"].items() if v) or "없음"
    dyn = " · ".join(
        f"{k} 최근접 {v['nearest_m']}m(500m 내 {v['count']}곳)" if v["nearest_m"] is not None else f"{k} {v['radius']}m 내 없음"
        for k, v in out["dynamic"].items()
    )
    conv = out["convenience"]
    food = out["food_study"]
    t(
        f"{zone['name']}: 편의점 {conv['CS2']['count']} · 음식점 {food['FD6']['count']} · 카페 {food['CE7']['count']} · "
        f"150m 내 소음시설 {noise_total}곳({noise_detail})" + (f" · {dyn}" if dyn else ""),
        "tool",
        zone_id=zone["zone_id"],
        sources=sources,
    )
    out["sources"] = sources
    out["errors"] = errors[:3]
    out["calls"] = len(jobs)
    return {"commercial_data": {zone["zone_id"]: out}, "execution_trace": t.events}
