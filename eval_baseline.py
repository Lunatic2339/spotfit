"""Evaluation for the "Evaluation & Failure-Case Handling" slide. Writes eval/results.md.

    uv run eval_baseline.py                 # all experiments
    uv run eval_baseline.py --only recovery # skip the OpenAI experiments

E1  Calculation accuracy: single LLM (no tools) vs Python, on random 환산월세 + 교통비 cases
E2  Single-LLM recommendation for the demo scenario, saved next to SpotFit's own answer
E3  0-result recovery: a static filter (no Loop B) vs SpotFit (Loop B) over a grid of
    tight scenarios; plus Loop A statistics (how often sparse samples were widened)
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time

from spotfit.config import ROOT, settings
from spotfit.prompts import BASELINE_PROMPT
from spotfit.runner import DEMO_REQUEST, run
from spotfit.scoring import commute_cost, converted_rent, fmt_man

OUT = ROOT / "eval"


def _llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.model_small, temperature=0, timeout=60, api_key=settings.openai_key)


# ---------------------------------------------------------------------------
def e1_calc_accuracy(n: int = 20) -> str:
    rng = random.Random(42)
    llm = _llm()
    rows, correct = [], 0
    for i in range(n):
        dep = rng.choice([300, 500, 1000, 1500, 2000, 3000, 5000]) * 10_000
        mon = rng.randrange(30, 85) * 10_000
        fare = rng.choice([0, 1500, 1550, 1650])
        days = rng.randint(2, 5)
        truth = round(converted_rent(dep, mon) + commute_cost(fare, days, cap=0)["cost_krw"])
        prompt = (
            f"보증금 {dep // 10_000}만 원, 월세 {mon // 10_000}만 원인 원룸이 있다. 연 전환율 4.5%로 환산월세"
            f"(월세 + 보증금×4.5%÷12)를 구하고, 편도 교통비 {fare}원으로 주 {days}회 등교(한 달 4주, 왕복)할 때의 "
            "월 교통비를 더한 실질 월 주거비를 원 단위 정수로 구해. 마지막 줄에 'ANSWER: <정수>' 형식으로만 답해."
        )
        text = llm.invoke(prompt).content
        try:
            got = int(text.strip().splitlines()[-1].split("ANSWER:")[-1].replace(",", "").replace("원", "").strip())
        except ValueError:
            got = None
        ok = got is not None and abs(got - truth) <= 1
        correct += ok
        rows.append(f"| {i + 1} | {dep // 10_000}/{mon // 10_000} | {fare} × 주{days}회 | {truth:,} | {got if got is None else f'{got:,}'} | {'✓' if ok else '✗'} |")
    head = (
        f"### E1. 계산 정확도 (단일 LLM `{settings.model_small}` vs Python)\n\n"
        f"정답률 **{correct}/{n} ({100 * correct / n:.0f}%)** · SpotFit은 Python 툴로 계산하므로 100%\n\n"
        "| # | 보증금/월세(만) | 교통 | 정답(원) | LLM(원) | |\n|---|---|---|---|---|---|\n"
    )
    return head + "\n".join(rows)


def e2_single_llm() -> str:
    req = DEMO_REQUEST
    prompt = BASELINE_PROMPT.format(
        school=req["school_name"], days=req["commute_days_per_week"], budget=req["max_budget_krw"] // 10_000,
        commute=req["max_commute_min"], lifestyle=req["lifestyle_text"],
    )
    answer = _llm().invoke(prompt).content
    settings.use_llm = "off"
    final = run(req, save=False)
    ours = "\n".join(
        f"| {r['rank']} | {r['name']} | {fmt_man(r['rent_median'])} (n={r['rent'].get('n', 0)}, {r['rent_window_months']}개월) "
        f"| {fmt_man(r['commute_cost']['cost_krw'])} | {fmt_man(r['effective_cost'])} | {'충족' if r['meets_constraints'] else '근접'} |"
        for r in final["top3_recommendations"]
    )
    return (
        "### E2. 같은 질문, 단일 LLM vs SpotFit\n\n"
        f"**프롬프트**\n\n> {prompt.replace(chr(10), ' ')}\n\n"
        f"**단일 LLM 답변 ({settings.model_small}, 도구 없음)**\n\n{answer}\n\n"
        "**SpotFit (실거래·ODsay·카카오 근거)**\n\n| 순위 | 구역 | 환산월세 중앙값 (근거) | 월 교통비 | 실질 월 주거비 | 조건 |\n|---|---|---|---|---|---|\n"
        + ours
        + f"\n\n원래 조건 통과 {len(final['track_results']['base']['passed'])}곳 → Loop B 이후 채택 트랙: "
        f"{final['report']['chosen_track']['label']}"
    )


def e3_recovery() -> str:
    settings.use_llm = "off"
    budgets = [400_000, 450_000, 500_000, 550_000]
    commutes = [10, 15, 20]
    texts = ["밤에 조용해야 하고 헬스장 필수", "카공 자주 하고 맛집 많은 곳"]
    rows, static_ok, agent_ok, loop_a, total = [], 0, 0, 0, 0
    grounded, recommended = 0, 0  # E4: recommended zones backed by >= 5 real rent deals
    for budget, commute, text in itertools.product(budgets, commutes, texts):
        final = run({**DEMO_REQUEST, "max_budget_krw": budget, "max_commute_min": commute, "lifestyle_text": text}, save=False)
        base = len(final["track_results"]["base"]["passed"])
        rs = final["relaxation_state"]
        chosen = len(final["track_results"][rs.get("chosen_track") or "base"]["passed"])
        a = sum("[Loop A]" in e["msg"] for e in final["execution_trace"])
        static_ok += base >= 2
        agent_ok += chosen >= 2
        loop_a += a
        total += 1
        for r in final["top3_recommendations"]:
            recommended += 1
            grounded += r["rent"].get("n", 0) >= 5
        rows.append(
            f"| {budget // 10_000}만 | {commute}분 | {text[:10]} | {base} | {rs['retry_count']} | {chosen} | "
            f"{final['report']['chosen_track']['label']} |"
        )
    sources = final["run_meta"]["api_sources"]
    return (
        "### E3. 0건 조건 복구율 (정적 필터 vs Loop B)\n\n"
        f"- 시나리오 {total}개 (예산 4 × 통학 3 × 성향 2), 데이터 출처: {sources}\n"
        f"- 정적 필터(완화 없음)로 2곳 이상 추천 가능: **{static_ok}/{total} ({100 * static_ok / total:.0f}%)**\n"
        f"- SpotFit Loop B 이후 2곳 이상 조건 통과: **{agent_ok}/{total} ({100 * agent_ok / total:.0f}%)**\n"
        f"- Loop A(표본 부족 확장) 발동: 실행당 평균 {loop_a / total:.1f}회\n"
        f"- E4 근거율: 추천 구역 {recommended}건 중 실거래 5건 이상 근거 **{grounded}건 ({100 * grounded / max(1, recommended):.0f}%)**"
        " (데이터 출처가 synthetic이면 의미 없음)\n\n"
        "| 예산 | 통학 | 성향 | 원래 통과 | 완화 횟수 | 최종 통과 | 채택 트랙 |\n|---|---|---|---|---|---|---|\n"
        + "\n".join(rows)
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["calc", "baseline", "recovery"])
    args = p.parse_args()
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    parts = [f"# SpotFit AI 평가 결과\n\n생성: {time.strftime('%Y-%m-%d %H:%M')} · 데이터 모드: {settings.data_mode}"]
    want = lambda k: args.only in (None, k)  # noqa: E731
    if want("calc") or want("baseline"):
        if not settings.openai_key:
            print("OPENAI_API_KEY 없음 → E1/E2 건너뜀")
        else:
            if want("calc"):
                print("E1 calc accuracy ...")
                parts.append(e1_calc_accuracy())
            if want("baseline"):
                print("E2 single-LLM baseline ...")
                parts.append(e2_single_llm())
    if want("recovery"):
        print("E3 recovery ...")
        parts.append(e3_recovery())
    if any(s for s in parts[1:]):
        OUT.mkdir(exist_ok=True)
        (OUT / "results.md").write_text("\n\n".join(parts) + "\n", "utf-8")
        print(f"saved {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
