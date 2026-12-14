"""Fill data/cache with REAL API responses before the presentation.

    uv run warm_cache.py --check      # one test call per API key
    uv run warm_cache.py              # run the demo scenarios in auto mode (cache misses -> live)
    uv run warm_cache.py --refresh    # re-download everything
    uv run warm_cache.py --places     # only the step ② place searches (대형마트, 다이소 ...)

Afterwards set SPOTFIT_DATA_MODE=offline (or pick "offline" in the UI):
the demo then never touches the network, and any cache miss shows up as SYNTHETIC.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from spotfit import zones
from spotfit.config import DYNAMIC_FETCH_M, PLACE_KEYWORDS, PLACE_MAX_M, settings
from spotfit.runner import DEMO_REQUEST, EXPLORE_REQUEST, PRESENTATION_EXPLORE, PRESENTATION_REQUEST, run, run_explore
from spotfit.tools import cache, kakao, molit, odsay

SCENARIOS = [
    # presentation: 중앙대 다빈치캠퍼스 (the UI's 실행 설정 scenarios)
    PRESENTATION_REQUEST,
    {**PRESENTATION_REQUEST, "max_budget_krw": 500_000, "max_commute_min": 25, "lifestyle_text": ""},
    # 서울캠퍼스 (tests, eval tables)
    DEMO_REQUEST,
    {**DEMO_REQUEST, "max_budget_krw": 600_000, "max_commute_min": 25, "lifestyle_text": "공원 산책 좋아하고 코인빨래방 가까우면 좋겠어요. 술집 많은 번화가는 별로."},
    {**DEMO_REQUEST, "commute_days_per_week": 5, "max_budget_krw": 550_000, "max_commute_min": 20, "lifestyle_text": "돈 아끼는 게 제일 중요하고 도서관에서 공부해요."},
]
EXTRA_KEYWORDS = ["헬스장", "스터디카페", "코인빨래방", "공원", "도서관", "필라테스", "수영장"]


def check_keys() -> None:
    for name, has, fn in [
        ("Kakao Local", settings.kakao_key, kakao.check),
        ("국토부 전월세 실거래가", settings.molit_key, molit.check),
        ("ODsay", settings.odsay_key, odsay.check),
    ]:
        if not has:
            print(f"  {name:<22} 키 없음 (.env)")
            continue
        try:
            print(f"  {name:<22} {fn()}")
        except Exception as exc:
            print(f"  {name:<22} 실패: {exc}")
    print(f"  {'OpenAI':<22} {'키 있음' if settings.openai_key else '키 없음 (규칙 기반으로 동작)'}")


def prefetch_keywords() -> None:
    """Cache the common dynamic keywords for every pool zone, so a different
    LLM keyword choice during the demo still hits the cache."""
    jobs = []
    for pool in zones.load_pools():
        for z in pool["zones"]:
            z, _ = zones.refine_zone(dict(z), pool["school"])
            jobs += [(kw, z) for kw in EXTRA_KEYWORDS]
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda j: kakao.search_keyword(j[0], j[1]["lat"], j[1]["lng"], DYNAMIC_FETCH_M, j[1].get("mock_poi")), jobs))
    print(f"  dynamic keyword prefetch: {len(jobs)} searches")


def prefetch_places() -> None:
    """Cache the step ② place searches (PLACE_KEYWORDS at PLACE_MAX_M) for every pool zone."""
    jobs = []
    for pool in zones.load_pools():
        for z in pool["zones"]:
            z, _ = zones.refine_zone(dict(z), pool["school"])
            jobs += [(kw, z) for kw in PLACE_KEYWORDS]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda j: kakao.search_keyword(j[0], j[1]["lat"], j[1]["lng"], PLACE_MAX_M, j[1].get("mock_poi")), jobs))
    bad = sorted({kw for (kw, _z), (_p, source, _e) in zip(jobs, results) if source == "synthetic"})
    print(f"  step ② place prefetch: {len(jobs)} searches" + (f", NOT cached: {bad}" if bad else ""))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--places", action="store_true", help="only the step ② place searches (PLACE_KEYWORDS)")
    args = p.parse_args()
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    print("API keys:")
    check_keys()
    if args.check:
        return
    if args.places:
        settings.data_mode = "refresh" if args.refresh else "auto"
        prefetch_places()
        print(f"  sources: {cache.summarize_stats()}")
        return
    if not any([settings.kakao_key, settings.molit_key, settings.odsay_key]):
        print("\nAPI 키가 하나도 없습니다. .env를 채운 뒤 다시 실행하세요.")
        return

    settings.data_mode = "refresh" if args.refresh else "auto"
    llm_modes = ["off"] + (["auto"] if settings.openai_key else [])
    settings.use_llm = "off"
    for req in (PRESENTATION_EXPLORE, EXPLORE_REQUEST):
        final = run_explore(req, save=False)
        print(f"\nBrowse {final['school']['name']}: {final['run_meta']['elapsed_sec']}s, sources {final['run_meta']['api_sources']}")
    for i, req in enumerate(SCENARIOS, 1):
        for llm in llm_modes:
            settings.use_llm = llm
            final = run(req, save=False)
            meta = final["run_meta"]
            print(
                f"\nScenario {i} (LLM {llm}): {meta['elapsed_sec']}s, sources {meta['api_sources']}, "
                f"Top3 = {[r['name'] for r in final['top3_recommendations']]}"
            )
            errors = {k: v for k, v in meta["api_stats"].items() if k.endswith(":error")}
            if errors:
                print(f"  API errors: {errors}")
    cache.reset_stats()
    prefetch_keywords()
    prefetch_places()
    print(f"  sources: {cache.summarize_stats()}")
    print("\n완료. 발표 때는 SPOTFIT_DATA_MODE=offline 또는 UI에서 'offline'을 선택하세요.")


if __name__ == "__main__":
    main()
