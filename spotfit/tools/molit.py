"""국토교통부 전월세 실거래가 API (공공데이터포털).

Three building types students actually rent:
    officetel  오피스텔 전월세   RTMSDataSvcOffiRent
    rowhouse   연립다세대 전월세 RTMSDataSvcRHRent
    detached   단독/다가구 전월세 RTMSDataSvcSHRent
Input: LAWD_CD (시군구 5자리), DEAL_YMD (YYYYMM). Output: XML items.
단독/다가구는 지번이 마스킹되므로 법정동 단위 분포로만 사용한다.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from ..config import settings
from . import mock
from .cache import SESSION, ApiError, fetch

ENDPOINTS = {
    "officetel": "https://apis.data.go.kr/1613000/RTMSDataSvcOffiRent/getRTMSDataSvcOffiRent",
    "rowhouse": "https://apis.data.go.kr/1613000/RTMSDataSvcRHRent/getRTMSDataSvcRHRent",
    "detached": "https://apis.data.go.kr/1613000/RTMSDataSvcSHRent/getRTMSDataSvcSHRent",
}
KIND_LABEL = {"officetel": "오피스텔", "rowhouse": "연립다세대", "detached": "단독다가구"}
PAGE_ROWS = 1000


def _num(text: str | None) -> float:
    text = (text or "").replace(",", "").strip()
    try:
        return float(text) if text else 0.0
    except ValueError:
        return 0.0


def _pick(item: dict, *keys: str) -> str:
    for k in keys:
        v = item.get(k)
        if v not in (None, ""):
            return v
    return ""


def _parse(xml_text: str) -> tuple[int, list[dict]]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ApiError(f"MOLIT non-XML response: {xml_text[:160]!r}") from exc
    code = root.findtext(".//resultCode") or root.findtext(".//returnReasonCode")
    if code not in (None, "00", "000"):
        msg = root.findtext(".//resultMsg") or root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg")
        raise ApiError(f"MOLIT error {code}: {msg}")
    total = int(_num(root.findtext(".//totalCount")))
    items = [{c.tag: (c.text or "").strip() for c in item} for item in root.iter("item")]
    return total, items


def _normalize(item: dict, kind: str) -> dict:
    year = _pick(item, "dealYear", "년")
    month = _pick(item, "dealMonth", "월")
    return {
        "kind": kind,
        "dong": _pick(item, "umdNm", "법정동").strip(),
        "deposit_krw": int(_num(_pick(item, "deposit", "보증금액", "보증금")) * 10_000),
        "monthly_krw": int(_num(_pick(item, "monthlyRent", "월세금액", "월세")) * 10_000),
        "area_m2": _num(_pick(item, "excluUseAr", "전용면적", "totalFloorAr", "계약면적")),
        "ym": f"{int(_num(year)):04d}{int(_num(month)):02d}" if year else "",
        "day": int(_num(_pick(item, "dealDay", "일"))),
        "build_year": _pick(item, "buildYear", "건축년도"),
        "name": _pick(item, "offiNm", "mhouseNm", "단지", "연립다세대"),
    }


def _live_month(kind: str, lawd_cd: str, ym: str) -> list[dict]:
    deals, page = [], 1
    while True:
        resp = SESSION.get(
            ENDPOINTS[kind],
            params={
                "serviceKey": settings.molit_key,
                "LAWD_CD": lawd_cd,
                "DEAL_YMD": ym,
                "pageNo": page,
                "numOfRows": PAGE_ROWS,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            raise ApiError(f"MOLIT {kind} HTTP {resp.status_code}: {resp.text[:160]}")
        total, items = _parse(resp.text)
        deals += [_normalize(i, kind) for i in items]
        if len(deals) >= total or not items:
            return deals
        page += 1


def fetch_month(kind: str, lawd_cd: str, ym: str):
    params = {"kind": kind, "LAWD_CD": lawd_cd, "DEAL_YMD": ym}
    return fetch(
        "molit_rent",
        params,
        lambda: _live_month(kind, lawd_cd, ym),
        lambda: mock.molit_month(kind, lawd_cd, ym),
        bool(settings.molit_key),
    )


def recent_months(n: int, today: date | None = None) -> list[str]:
    """Last n complete months (the current month is skipped: 30-day reporting lag)."""
    today = today or date.today()
    y, m = today.year, today.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y:04d}{m:02d}")
    return out


def collect(lawd_cd: str, dongs: list[str], months: int) -> dict:
    """All rent deals of the given 법정동(s) over the last `months` months."""
    jobs = [(k, ym) for ym in recent_months(months) for k in ENDPOINTS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda job: fetch_month(job[0], lawd_cd, job[1]), jobs))
    deals, sources, errors = [], {}, []
    for (kind, ym), (payload, source, error) in zip(jobs, results):
        sources[source] = sources.get(source, 0) + 1
        if error:
            errors.append(f"{KIND_LABEL[kind]} {ym}: {error}")
        deals += [d for d in (payload or []) if d.get("dong") in dongs]
    return {"deals": deals, "sources": sources, "errors": errors, "calls": len(jobs)}


def check() -> str:
    total, _ = _parse(
        SESSION.get(
            ENDPOINTS["officetel"],
            params={"serviceKey": settings.molit_key, "LAWD_CD": "11590", "DEAL_YMD": recent_months(1)[0], "pageNo": 1, "numOfRows": 1},
            timeout=15,
        ).text
    )
    return f"ok (동작구 오피스텔 {recent_months(1)[0]}: {total}건)"
