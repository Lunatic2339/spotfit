"""SYNTHETIC data generators, used only when an API key is missing (or in mock mode).

Values are seeded from the zone pool hints so runs are reproducible, and every
payload built here is reported with source="synthetic" so the UI can label it.
They are placeholders for development, not real market data.
"""

from __future__ import annotations

import hashlib
import math
import random

from ..config import CONVERSION_RATE

# (lawd_cd, dong) -> {"converted_rent_man": float, "deals_per_month": float}
DONG_HINTS: dict[tuple[str, str], dict] = {}
DEFAULT_MARKET_HINT = {"converted_rent_man": 55.0, "deals_per_month": 6.0}


def register_dong(lawd_cd: str, dong: str, hint: dict | None) -> None:
    key = (lawd_cd, dong)
    if hint:
        DONG_HINTS[key] = hint
    else:
        DONG_HINTS.setdefault(key, dict(DEFAULT_MARKET_HINT))


def _rng(*parts) -> random.Random:
    seed = int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
    return random.Random(seed)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


# ---------------------------------------------------------------------------
# MOLIT rent transactions
# ---------------------------------------------------------------------------
KIND_SHARE = {"officetel": 0.35, "rowhouse": 0.40, "detached": 0.25}
DEPOSITS_MAN = [300, 500, 500, 1000, 1000, 1000, 1000, 2000, 3000, 5000]


def molit_month(kind: str, lawd_cd: str, ym: str) -> list[dict]:
    deals: list[dict] = []
    for (lawd, dong), hint in DONG_HINTS.items():
        if lawd != lawd_cd:
            continue
        rng = _rng("molit", kind, lawd, dong, ym)
        n = _poisson(rng, hint["deals_per_month"] * KIND_SHARE.get(kind, 0.3))
        for _ in range(n):
            small = rng.random() < 0.8
            area = round(rng.uniform(14, 33) if small else rng.uniform(34, 59), 2)
            target = hint["converted_rent_man"] * math.exp(rng.gauss(0, 0.12))
            if not small:
                target *= 1 + (area - 25) / 60
            deposit = rng.choice(DEPOSITS_MAN)
            monthly = max(5, round(target - deposit * CONVERSION_RATE / 12))
            deals.append(_deal(kind, dong, ym, rng, deposit, monthly, area))
        if rng.random() < 0.3:  # an occasional 전세 contract (filtered out later)
            deals.append(_deal(kind, dong, ym, rng, rng.choice([15000, 18000, 22000]), 0, 30.0))
    return deals


def _deal(kind, dong, ym, rng, deposit_man, monthly_man, area) -> dict:
    return {
        "kind": kind,
        "dong": dong,
        "deposit_krw": int(deposit_man * 10_000),
        "monthly_krw": int(monthly_man * 10_000),
        "area_m2": area,
        "ym": ym,
        "day": rng.randint(1, 28),
        "build_year": str(rng.randint(1990, 2022)),
        "name": "",
    }


# ---------------------------------------------------------------------------
# Kakao Local places
# ---------------------------------------------------------------------------
# label -> (hint field, expected count at the standard radius, standard radius m)
POI_PROFILE = {
    "CS2": ("convenience", 12, 400),
    "MT1": ("convenience", 2, 400),
    "HP8": ("convenience", 10, 400),
    "PM9": ("convenience", 6, 400),
    "다이소": ("convenience", 1.4, 400),
    "세탁소": ("laundry", 3, 400),
    "FD6": ("food", 150, 400),
    "CE7": ("food", 45, 400),
    "스터디카페": ("study", 5, 400),
    "술집": ("nightlife", 9, 150),
    "호프": ("nightlife", 4, 150),
    "노래방": ("nightlife", 3, 150),
    "PC방": ("nightlife", 3, 150),
    "모텔": ("nightlife", 2.2, 150),
    "헬스장": ("gym", 5, 500),
    "필라테스": ("gym", 4, 500),
    "코인빨래방": ("laundry", 2, 500),
    "빨래방": ("laundry", 2, 500),
    "공원": ("park", 2, 500),
    "도서관": ("library", 1.2, 500),
}


def places(label: str, lat: float, lng: float, radius: int, hint: dict | None) -> dict:
    field, expected, std_radius = POI_PROFILE.get(label, ("other", 2, 500))
    level = (hint or {}).get(field, (hint or {}).get("other", 0.4))
    rng = _rng("poi", label, round(lat, 4), round(lng, 4), radius)
    lam = level * expected * (radius / std_radius) ** 2
    count = _poisson(rng, lam)
    items = []
    for i in range(min(count, 15)):
        # nearer places for denser areas
        dist = radius * math.sqrt(rng.random()) * (1.15 - 0.5 * level)
        angle = rng.random() * 2 * math.pi
        dlat = dist * math.cos(angle) / 111_000
        dlng = dist * math.sin(angle) / (111_000 * math.cos(math.radians(lat)))
        items.append(
            {
                "id": f"syn-{label}-{round(lat, 4)}-{round(lng, 4)}-{i}",
                "name": f"{label} (synthetic {i + 1})",
                "category": label,
                "distance_m": int(min(dist, radius)),
                "lat": round(lat + dlat, 6),
                "lng": round(lng + dlng, 6),
                "url": "",
            }
        )
    items.sort(key=lambda p: p["distance_m"])
    return {"total_count": count, "places": items}


# ---------------------------------------------------------------------------
# ODsay transit
# ---------------------------------------------------------------------------
def transit(hint: dict | None, straight_m: float) -> dict:
    if hint:
        return {
            "mode": hint.get("mode", "transit"),
            "total_min": int(hint["min"]),
            "fare": int(hint.get("fare", 0 if hint.get("mode") == "walk" else 1550)),
            "transfers": int(hint.get("transfers", 0)),
            "walk_m": int(hint.get("walk_m", 600)),
            "summary": hint.get("summary", "대중교통"),
        }
    km = straight_m / 1000
    return {
        "mode": "transit",
        "total_min": round(10 + km * 3.4),
        "fare": 1550 + (100 * math.ceil((km - 10) / 5) if km > 10 else 0),
        "transfers": 0 if km < 4 else 1,
        "walk_m": 700,
        "summary": "대중교통 (추정)",
    }
