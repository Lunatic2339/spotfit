"""ODsay 대중교통 길찾기 (searchPubTransPathT) + walking fallback.

ODsay refuses origin/destination pairs closer than 700 m, and students living
next to campus walk anyway, so short trips are computed as walking (fare 0).
"""

from __future__ import annotations

import math

from ..config import WALK_ONLY_M, settings
from . import mock
from .cache import SESSION, ApiError, fetch

URL = "https://api.odsay.com/v1/api/searchPubTransPathT"
WALK_M_PER_MIN = 72  # ~4.3 km/h
DETOUR = 1.3  # street network vs straight line


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def walking(straight_m: float) -> dict:
    meters = straight_m * DETOUR
    return {
        "mode": "walk",
        "total_min": max(1, round(meters / WALK_M_PER_MIN)),
        "fare": 0,
        "transfers": 0,
        "walk_m": round(meters),
        "summary": f"도보 약 {meters / 1000:.1f}km",
    }


def _summary(path: dict) -> str:
    legs = []
    for sp in path.get("subPath", []):
        t = sp.get("trafficType")
        lane = (sp.get("lane") or [{}])[0]
        if t == 1:
            legs.append(f"{lane.get('name', '지하철')} {sp.get('startName', '')}→{sp.get('endName', '')}")
        elif t == 2:
            legs.append(f"버스 {lane.get('busNo', '')} {sp.get('startName', '')}→{sp.get('endName', '')}")
    return " → ".join(legs) or "대중교통"


def _live(sx: float, sy: float, ex: float, ey: float) -> dict | None:
    resp = SESSION.get(
        URL,
        params={"SX": sx, "SY": sy, "EX": ex, "EY": ey, "OPT": 0, "apiKey": settings.odsay_key},
        timeout=15,
    )
    if resp.status_code != 200:
        raise ApiError(f"ODsay HTTP {resp.status_code}: {resp.text[:160]}")
    data = resp.json()
    if "error" in data:
        err = data["error"]
        err = err[0] if isinstance(err, list) else err
        code = str(err.get("code", ""))
        if code in ("-98", "-99"):  # too close / no route -> walk
            return None
        raise ApiError(f"ODsay error {code}: {err.get('msg') or err.get('message')}")
    paths = data.get("result", {}).get("path", [])
    if not paths:
        return None
    best = min(paths, key=lambda p: p["info"]["totalTime"])
    info = best["info"]
    rides = int(info.get("busTransitCount", 0)) + int(info.get("subwayTransitCount", 0))
    return {
        "mode": "transit",
        "total_min": int(info["totalTime"]),
        "fare": int(info.get("payment", 0)),
        "transfers": max(0, rides - 1),
        "walk_m": int(info.get("totalWalk", 0)),
        "summary": _summary(best),
    }


def route(o_lat: float, o_lng: float, d_lat: float, d_lng: float, hint: dict | None = None):
    """Returns (route, source, error). route = {mode,total_min,fare,transfers,walk_m,summary}."""
    straight = haversine_m(o_lat, o_lng, d_lat, d_lng)
    walk = walking(straight)
    if straight < WALK_ONLY_M:
        return walk, "computed", None

    params = {"SX": round(o_lng, 6), "SY": round(o_lat, 6), "EX": round(d_lng, 6), "EY": round(d_lat, 6)}
    transit, source, error = fetch(
        "odsay_route",
        params,
        lambda: _live(params["SX"], params["SY"], params["EX"], params["EY"]),
        lambda: mock.transit(hint, straight),
        bool(settings.odsay_key),
    )
    if transit is None:
        return walk, source, error
    # Walk if it is about as fast as riding (and free).
    if transit.get("mode") == "walk" or walk["total_min"] <= transit["total_min"] + 3:
        return walk, source, error
    return transit, source, error


def check() -> str:
    r = _live(126.9634, 37.5088, 126.9426, 37.5139)  # 흑석역 -> 노량진역
    return f"ok ({r['total_min']}분, {r['fare']}원)" if r else "ok (no route)"
