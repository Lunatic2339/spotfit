"""Terminal runner: prints the live agent trace and the Top 3.

    uv run run_cli.py                      # demo scenario (중앙대 다빈치, 38만 원, 15분, 헬스장 필수)
    uv run run_cli.py --mode offline       # cache only (presentation backup)
    uv run run_cli.py --budget 60 --commute 25 --days 5 --text "조용하고 공원 산책 좋아함"
"""

from __future__ import annotations

import argparse
import sys

from spotfit.config import settings
from spotfit.runner import PRESENTATION_REQUEST, run
from spotfit.scoring import fmt_man

COLOR = {"info": "37", "tool": "36", "reflect": "35;1", "warn": "33", "decision": "32;1", "result": "34"}


def show(event: dict) -> None:
    color = COLOR.get(event["level"], "37")
    print(f"\x1b[{color}m[{event['agent']}] {event['msg']}\x1b[0m", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--school", default=PRESENTATION_REQUEST["school_name"])
    p.add_argument("--days", type=int, default=PRESENTATION_REQUEST["commute_days_per_week"])
    p.add_argument("--budget", type=float, default=PRESENTATION_REQUEST["max_budget_krw"] / 10_000, help="환산월세 상한 (만 원)")
    p.add_argument("--commute", type=int, default=PRESENTATION_REQUEST["max_commute_min"], help="최대 편도 통학 (분)")
    p.add_argument("--text", default=PRESENTATION_REQUEST["lifestyle_text"])
    p.add_argument("--mode", choices=["auto", "offline", "refresh", "mock"], default=None)
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args()

    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if args.mode:
        settings.data_mode = args.mode
    if args.no_llm:
        settings.use_llm = "off"

    request = {
        "school_name": args.school,
        "commute_days_per_week": args.days,
        "max_budget_krw": int(args.budget * 10_000),
        "max_commute_min": args.commute,
        "lifestyle_text": args.text,
    }
    print(f"mode={settings.data_mode} keys={settings.key_status()} llm={settings.llm_enabled()}\n")
    final = run(request, on_event=show)

    print("\n=== Top 3 ===")
    for r in final["top3_recommendations"]:
        flag = "" if r["meets_constraints"] else "  (조건 근접: " + ", ".join(x["text"] for x in r["fail_reasons"]) + ")"
        print(
            f"{r['rank']}. {r['name']}  종합 {r['composite']:.1f}점  실질 {fmt_man(r['effective_cost'])} "
            f"(환산월세 {fmt_man(r['rent_median'])} + 교통 {fmt_man(r['commute_cost']['cost_krw'])})  "
            f"편도 {r['commute_min']}분{flag}"
        )
    print("\n" + final["report"]["narrative"])
    meta = final["run_meta"]
    print(f"\n[{meta['elapsed_sec']}s] API sources: {meta['api_sources']}  saved: {meta.get('saved_to')}")


if __name__ == "__main__":
    main()
