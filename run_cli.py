"""Terminal backup of the demo: the ① 둘러보기 graph with its live agent trace, the real
monthly cost per zone, then ② conditions added one at a time (same code as the app).

    uv run run_cli.py --mode offline                 # 다빈치 → 대형마트 도보 20분 · 헬스장 도보 10분 · 다이소
    uv run run_cli.py --cond "예산 45만" --cond "통학 20분"
    uv run run_cli.py --school "중앙대학교 서울캠퍼스" --cond "헬스장 도보 5분"
"""

from __future__ import annotations

import argparse
import sys

from spotfit import filters
from spotfit.config import MIN_RELIABLE_SAMPLES, settings
from spotfit.runner import PRESENTATION_EXPLORE, run_explore
from spotfit.scoring import fmt_man

COLOR = {"info": "37", "tool": "36", "reflect": "35;1", "warn": "33", "decision": "32;1", "result": "34"}
DEMO_CONDITIONS = ["대형마트 도보 20분", "헬스장 도보 10분", "다이소"]


def show(event: dict) -> None:
    color = COLOR.get(event["level"], "37")
    print(f"\x1b[{color}m[{event['agent']}] {event['msg']}\x1b[0m", flush=True)


def nearest(m: dict, kw: str) -> str:
    entry = m.get("places", {}).get(kw) or {}
    found = [p for p in entry.get("places") or [] if p.get("distance_m") is not None]
    if not found:
        return f"{kw} 없음"
    p = min(found, key=lambda p: p["distance_m"])
    return f"{kw} {p['distance_m']}m({p['name']})"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--school", default=PRESENTATION_EXPLORE["school_name"])
    p.add_argument("--days", type=int, default=PRESENTATION_EXPLORE["commute_days_per_week"])
    p.add_argument("--text", default="", help="① '같이 볼 장소·조건'")
    p.add_argument("--cond", action="append", help="② 조건, 여러 번 (기본: 시연 조건 3개)")
    p.add_argument("--mode", choices=["auto", "offline", "refresh", "mock"], default=None)
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args()

    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if args.mode:
        settings.data_mode = args.mode
    if args.no_llm:
        settings.use_llm = "off"

    print(f"mode={settings.data_mode} keys={settings.key_status()} llm={settings.llm_enabled()}\n")
    print("=== ① 둘러보기 ===")
    request = {"school_name": args.school, "commute_days_per_week": args.days, "lifestyle_text": args.text}
    res = run_explore(request, on_event=show)
    metrics, keywords = res["zone_evaluations"], res["explore"]["keywords"]

    print(f"\n=== 한 달 실제 비용 = 환산월세 + 통학 교통비 (주 {args.days}회) ===")
    for m in sorted(metrics.values(), key=lambda m: m["effective_cost"] if m["effective_cost"] is not None else 9e9):
        cc, n = m["commute_cost"], m["rent"].get("n", 0)
        fare = "도보" if m["commute_mode"] == "walk" else f"{m['fare_one_way']:,}원×{cc['trips']}"
        print(
            f"  {m['name']:<16} 환산월세 {fmt_man(m['rent_median'])} + 교통 {fmt_man(cc['cost_krw'])}({fare}) "
            f"= {fmt_man(m['effective_cost'])}  · 통학 {m['commute_min']}분 · 실거래 {n}건" + (" ⚠" if n < MIN_RELIABLE_SAMPLES else "")
        )

    print("\n=== ② 조건 걸기 ===")
    conds: list[dict] = []
    for text in args.cond or DEMO_CONDITIONS:
        got = filters.interpret(text, keywords)
        if not got["conditions"]:
            print(f"  '{text}': 확인할 수 있는 조건이 아님 {got['unsupported']}")
            continue
        conds, _ = filters.merge(conds, got["conditions"])
        places = filters.ensure_places(metrics, conds)
        if places["fetched"]:
            show({"agent": "Commercial", "level": "tool", "msg": f"새 장소 {places['fetched']} → 상권 {len(metrics)}곳 카카오 반경 검색"})
        if places["missing"]:
            conds = [c for c in conds if not (c["type"] == "place" and c["keyword"] in places["missing"])]
            show({"agent": "Commercial", "level": "warn", "msg": f"{places['missing']}: 저장된 데이터가 없고 카카오에 연결하지 못해 뺌"})
        out = filters.apply(metrics, conds)
        names = ", ".join(metrics[z]["name"] for z in out["remaining"]) or "없음"
        show({"agent": "Filter", "level": "result", "msg": f"+ {text} → 남은 {len(out['remaining'])}곳: {names}"})

    sug = filters.suggest(metrics, conds)
    if sug:
        show({"agent": "Critic", "level": "warn", "msg": f"남은 {sug['left']}곳 — 탈락 사유: {sug['diagnosis']}"})
        for o in sug["options"][:4]:
            show({"agent": "Critic", "level": "reflect", "msg": f"  {o['label']} → {len(o['remaining'])}곳"})
    out = filters.apply(metrics, conds)
    place_kw = [c["keyword"] for c in conds if c["type"] == "place"]
    print(f"\n=== 남은 상권 {len(out['remaining'])}곳 ===")
    for z in out["remaining"]:
        m = metrics[z]
        print(f"  {m['name']}: 실질 {fmt_man(m['effective_cost'])} · 통학 {m['commute_min']}분 · " + " · ".join(nearest(m, k) for k in place_kw))
    for z, reasons in out["reasons"].items():
        print(f"  ✗ {metrics[z]['name']}: " + " · ".join(r["text"] for r in reasons))


if __name__ == "__main__":
    main()
