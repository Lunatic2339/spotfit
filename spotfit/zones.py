"""Candidate zone pools and dynamic zone discovery.

A pool file (data/zone_pools/*.json) lists curated zones for one school, split
into tier 1 (first search) and tier 2 (outer zones the critic may add in Loop B).
For a school without a pool, zones are discovered live with Kakao: subway
stations (SW8) around the school -> coord2regioncode -> 법정동.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from .config import POOL_DIR, settings
from .tools import kakao, mock
from .tools.odsay import haversine_m

TIER1_RADIUS_M = 2_500
TIER2_RADIUS_M = 6_000


def _norm(text: str) -> str:
    return re.sub(r"[\s·\-_()]", "", text or "").lower()


@lru_cache(maxsize=1)
def load_pools() -> tuple[dict, ...]:
    pools = []
    for path in sorted(POOL_DIR.glob("*.json")):
        pool = json.loads(path.read_text("utf-8"))
        pool["_file"] = path.name
        for z in pool["zones"]:
            z.setdefault("market_dongs", [z["dong"]])
            for dong in z["market_dongs"]:
                mock.register_dong(z["lawd_cd"], dong, z.get("mock_market"))
        pools.append(pool)
    return tuple(pools)


def school_names() -> list[str]:
    return [p["school"]["name"] for p in load_pools()]


def find_pool(school_name: str) -> dict | None:
    """Most specific match wins: '중앙대 다빈치' picks the 다빈치 pool even though
    '중앙대' alone is an alias of the Seoul campus."""
    q = _norm(school_name)
    if not q:
        return None
    best, best_score = None, (0, 0)
    for pool in load_pools():
        for name in [pool["school"]["name"], *pool["school"].get("aliases", [])]:
            n = _norm(name)
            if not n:
                continue
            if n == q:
                score = (2, len(n))
            elif n in q:
                score = (1, len(n))
            elif q in n:
                score = (0, len(q))
            else:
                continue
            if score > best_score:
                best, best_score = pool, score
    return best


def refine_zone(zone: dict, school: dict) -> tuple[dict, list[str]]:
    """Live only: snap the zone to Kakao's coordinates and verify its 법정동."""
    notes: list[str] = []
    if not settings.kakao_key or settings.data_mode == "mock":
        return zone, notes
    zone = dict(zone)
    if zone.get("anchor"):
        hit, _, _ = kakao.geocode(zone["anchor"], near=(school["lat"], school["lng"]), radius=12_000)
        if hit and haversine_m(hit["lat"], hit["lng"], zone["lat"], zone["lng"]) < 800:
            zone["lat"], zone["lng"] = round(hit["lat"], 6), round(hit["lng"], 6)
    region, _, _ = kakao.region_code(zone["lat"], zone["lng"])
    if region:
        zone["b_code"] = region["b_code"]
        if (region["lawd_cd"], region["dong"]) != (zone["lawd_cd"], zone["dong"]):
            notes.append(
                f"{zone['name']}: 좌표→법정동 보정 {zone['dong']}({zone['lawd_cd']}) → "
                f"{region['dong']}({region['lawd_cd']})"
            )
            zone["lawd_cd"], zone["dong"] = region["lawd_cd"], region["dong"]
            if region["dong"] not in zone["market_dongs"]:
                zone["market_dongs"] = [region["dong"], *zone["market_dongs"]]
    for dong in zone["market_dongs"]:
        mock.register_dong(zone["lawd_cd"], dong, zone.get("mock_market"))
    return zone, notes


def discover_zones(school: dict, max_per_tier: int = 6) -> list[dict]:
    """No pool for this school: build zones from nearby subway stations (live Kakao)."""
    payload, _, _ = kakao.search_category("SW8", school["lat"], school["lng"], TIER2_RADIUS_M)
    zones, seen = [], set()
    region, _, _ = kakao.region_code(school["lat"], school["lng"])
    if region:
        seen.add(region["dong"])
        zones.append(_zone("Z1", f"{school['name']} 인근", school["lat"], school["lng"], region, 1, "학교 앞"))
    stations = sorted((payload or {}).get("places", []), key=lambda p: p["distance_m"] or 0)
    for st in stations:
        reg, _, _ = kakao.region_code(st["lat"], st["lng"])
        if not reg or reg["dong"] in seen:
            continue
        seen.add(reg["dong"])
        tier = 1 if (st["distance_m"] or 0) <= TIER1_RADIUS_M else 2
        if sum(1 for z in zones if z["tier"] == tier) >= max_per_tier:
            continue
        zones.append(_zone(f"Z{len(zones) + 1}", f"{st['name'].split()[0]}·{reg['dong']}", st["lat"], st["lng"], reg, tier, st["name"]))
    for z in zones:
        mock.register_dong(z["lawd_cd"], z["dong"], None)
    return zones


def _zone(zone_id, name, lat, lng, region, tier, anchor) -> dict:
    return {
        "zone_id": zone_id,
        "name": name,
        "tier": tier,
        "anchor": anchor,
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "lawd_cd": region["lawd_cd"],
        "dong": region["dong"],
        "market_dongs": [region["dong"]],
        "b_code": region.get("b_code"),
    }
