"""Kakao Local API: geocoding, coord -> 법정동 code, category / keyword radius search.

Docs: https://developers.kakao.com/docs/latest/ko/local/dev-guide
"""

from __future__ import annotations

import re

from ..config import settings
from . import mock
from .cache import SESSION, ApiError, fetch

BASE = "https://dapi.kakao.com"


def _get(path: str, params: dict) -> dict:
    resp = SESSION.get(
        BASE + path,
        params=params,
        headers={"Authorization": f"KakaoAK {settings.kakao_key}"},
        timeout=10,
    )
    if resp.status_code != 200:
        raise ApiError(f"Kakao {path} HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def _place(doc: dict) -> dict:
    dist = doc.get("distance")
    return {
        "id": doc.get("id"),
        "name": doc.get("place_name"),
        "category": doc.get("category_name"),
        "distance_m": int(dist) if dist not in (None, "") else None,
        "lat": float(doc["y"]),
        "lng": float(doc["x"]),
        "url": doc.get("place_url", ""),
        "address": doc.get("road_address_name") or doc.get("address_name", ""),
    }


def relevant(query: str, place: dict) -> bool:
    """Kakao matches a keyword anywhere in a place name, so '공원' also finds
    '세븐일레븐 안성낙원공원점' (a store branch named after a park) and '공원식당'.
    Keep a place when Kakao's category holds the keyword, when the name does not hold it
    (Kakao matched it another way: 'ATTO GYM' for 헬스장), or when a word of the name ends
    with it ('청룡공원', '행복마트'). Drop it when the keyword only sits inside a longer word."""
    q = re.sub(r"\s+", "", query or "").lower()
    if not q or q in re.sub(r"\s+", "", place.get("category") or "").lower():
        return True
    words = [w for w in (place.get("name") or "").lower().split() if q in w]
    return not words or any(w.endswith(q) for w in words)


def _relevant_only(query: str, result: tuple) -> tuple:
    payload, source, error = result
    if payload and payload.get("places"):
        payload = {**payload, "places": [p for p in payload["places"] if relevant(query, p)]}
    return payload, source, error


def _paged(path: str, params: dict, max_pages: int) -> dict:
    places, total = [], 0
    for page in range(1, max_pages + 1):
        data = _get(path, {**params, "page": page, "size": 15})
        meta = data.get("meta", {})
        total = int(meta.get("total_count", 0))
        places += [_place(d) for d in data.get("documents", [])]
        if meta.get("is_end", True):
            break
    return {"total_count": total, "places": places}


def search_category(code: str, lat: float, lng: float, radius: int, hint: dict | None = None):
    """Category group search (CS2, MT1, HP8, PM9, FD6, CE7, SW8 ...).

    Returns (payload, source, error); payload = {"total_count", "places"[<=15]}.
    """
    params = {
        "category_group_code": code,
        "x": f"{lng:.6f}",
        "y": f"{lat:.6f}",
        "radius": int(radius),
        "sort": "distance",
    }
    return fetch(
        "kakao_category",
        params,
        lambda: _paged("/v2/local/search/category.json", params, max_pages=1),
        lambda: mock.places(code, lat, lng, radius, hint),
        bool(settings.kakao_key),
    )


def search_keyword(
    query: str,
    lat: float,
    lng: float,
    radius: int,
    hint: dict | None = None,
    all_pages: bool = False,
):
    """Keyword search inside a radius. all_pages=True collects up to 45 places
    (needed to de-duplicate overlapping noise keywords like 술집/호프)."""
    params = {
        "query": query,
        "x": f"{lng:.6f}",
        "y": f"{lat:.6f}",
        "radius": int(radius),
        "sort": "distance",
        "all_pages": all_pages,
    }
    api_params = {k: v for k, v in params.items() if k != "all_pages"}
    result = fetch(
        "kakao_keyword",
        params,
        lambda: _paged("/v2/local/search/keyword.json", api_params, max_pages=3 if all_pages else 1),
        lambda: mock.places(query, lat, lng, radius, hint),
        bool(settings.kakao_key),
    )
    return _relevant_only(query, result)


def geocode(query: str, near: tuple[float, float] | None = None, radius: int = 10_000):
    """Find a place (school, station) by name. Returns first match or None."""
    params = {"query": query}
    if near:
        params.update({"y": f"{near[0]:.6f}", "x": f"{near[1]:.6f}", "radius": radius})

    def live():
        docs = _get("/v2/local/search/keyword.json", {**params, "size": 5}).get("documents", [])
        if not docs:
            docs = _get("/v2/local/search/address.json", {"query": query}).get("documents", [])
            if not docs:
                return None
            d = docs[0]
            return {"name": d.get("address_name"), "lat": float(d["y"]), "lng": float(d["x"]), "address": d.get("address_name")}
        d = docs[0]
        return {
            "name": d.get("place_name"),
            "lat": float(d["y"]),
            "lng": float(d["x"]),
            "address": d.get("road_address_name") or d.get("address_name"),
            "category": d.get("category_name"),
        }

    return fetch("kakao_geocode", params, live, lambda: None, bool(settings.kakao_key))


def region_code(lat: float, lng: float):
    """Coordinate -> 법정동 (B) code. lawd_cd = first 5 digits (시군구).

    In 읍·면 areas the 법정동 is a 리: MOLIT writes it as '대덕면 내리', so the
    name joins Kakao's 3rd and 4th depth the same way.
    """
    params = {"x": f"{lng:.6f}", "y": f"{lat:.6f}"}

    def live():
        docs = _get("/v2/local/geo/coord2regioncode.json", params).get("documents", [])
        for d in docs:
            if d.get("region_type") == "B":
                code = d.get("code", "")
                dong = " ".join(p for p in (d.get("region_3depth_name"), d.get("region_4depth_name")) if p)
                return {
                    "b_code": code,
                    "lawd_cd": code[:5],
                    "sigungu": d.get("region_2depth_name"),
                    "dong": dong,
                }
        return None

    return fetch("kakao_region", params, live, lambda: None, bool(settings.kakao_key))


def check() -> str:
    """One cheap call to verify the key (used by warm_cache.py --check)."""
    _get("/v2/local/search/keyword.json", {"query": "흑석역", "size": 1})
    return "ok"
