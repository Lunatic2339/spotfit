"""💬 Verified chat agent (OpenAI tool calling, LangGraph).

    START -> chat_agent <-> tools (ToolNode) -> ... -> verifier --pass--> END
                 ^                                      |
                 +---------- rewrite (max 2) ------------+ --still failing--> facts-only answer

The LLM may talk, but it cannot invent a fact:
  * every fact comes from a tool: Kakao Local (real place names, distances, links),
    MOLIT deals and the Python scorer (through the last search), or a fresh agent search;
  * tool outputs already carry the exact strings to quote (numbers with units,
    names in 「」), so the model never converts or rounds;
  * the verifier checks every number and every 「name」 in the draft against the
    tool outputs of the conversation (and the user's own words) before it is shown;
  * facts Kakao cannot give (opening hours, prices, reviews) must be declared
    unverifiable instead of guessed.
"""

from __future__ import annotations

import json
import re
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from .config import MIN_RELIABLE_SAMPLES, WALK_M_PER_MIN
from .llm import chat as get_llm
from .llm import numbers_in, unknown_numbers
from .runner import run, run_explore
from .scoring import fmt_man, tradeoff
from .tools import kakao
from .trace import Tracer, emit

MAX_REWRITES = 2
NAME_RE = re.compile(r"「([^」]{1,40})」")
# Facts no tool provides: an answer may mention them only to say they can't be confirmed
UNVERIFIABLE = ("영업시간", "24시간", "이용료", "가격대", "회원권", "리뷰", "평점", "후기", "시설 상태")
CANNOT = ("확인할 수 없", "확인이 어렵", "알 수 없")

SYSTEM = """너는 SpotFit AI의 '검증형 자취 생활권 상담 에이전트'다. 학교: {school}, 주 {days}회 등교.

규칙
1. 장소, 거리, 개수, 가격, 시간 같은 사실은 반드시 도구 결과에서만 가져온다. 기억이나 추측으로 말하지 않는다.
2. 도구 결과의 숫자와 단위를 그대로 옮겨 쓴다. 직접 계산, 반올림, 단위 환산 금지. 두 구역 비교는 compare_zones를 쓴다.
3. 구역 이름과 장소 이름은 도구 결과의 「」 표기를 그대로 쓴다 (예: 「차골길 원룸촌」).
4. 도구가 주지 않는 정보(영업시간, 24시간 여부, 이용료, 리뷰, 시설 상태)는 "카카오 장소 데이터로는 확인할 수 없어요"라고 말하고 카카오맵 링크 확인을 권한다.
5. 특정 시설이 있는지, 얼마나 가까운지 물으면 search_places로 확인한다. 0곳이면 0곳이라고 말한다.
6. 조건을 바꿔 다시 찾아 달라고 하면 run_search를 호출한다. "도보 N분 이내 OO" 같은 조건은 required_places로 넘긴다.
7. 동네 정보가 필요하면 get_zone_facts를 쓴다. 결과가 아직 없으면 도구가 먼저 주변을 조사한다.
8. 시세가 '신뢰 불가'인 구역은 가격을 말하지 않는다.
9. run_search 결과의 '채택 트랙'이 '원래 조건'이 아니면, 원래 조건으로 통과한 곳이 몇 곳이었고 무엇을 완화했는지 먼저 밝힌다.
10. 한국어로 3~6문장, 결론 먼저. 표, 제목, 목록 기호 없이 쓴다."""

FEEDBACK = """[검증기] 아래 내용이 도구 결과로 확인되지 않았습니다.
{problems}
도구 결과에 있는 값과 「」 이름만 그대로 쓰거나, 필요한 도구를 다시 호출해 확인한 뒤 답을 고쳐 쓰세요.
도구가 주지 않는 정보는 확인할 수 없다고 말하세요."""


# ---------------------------------------------------------------------------
# Verifier (deterministic)
# ---------------------------------------------------------------------------
def verify(text: str, facts: str, user_text: str = "") -> dict:
    allowed = facts + "\n" + user_text
    bad_numbers = unknown_numbers(text, allowed, small_ok=3)
    names = NAME_RE.findall(text)
    bad_names = [n for n in names if f"「{n}」" not in facts]
    says_cannot = any(c in text for c in CANNOT)
    risky = [w for w in UNVERIFIABLE if w in text and w not in facts and not says_cannot]
    return {
        "ok": not (bad_numbers or bad_names or risky),
        "numbers_checked": len(numbers_in(text)),
        "names_checked": len(names),
        "bad_numbers": bad_numbers,
        "bad_names": bad_names,
        "risky": risky,
    }


def problems_text(report: dict) -> str:
    lines = []
    if report["bad_numbers"]:
        lines.append(f"- 도구 결과에 없는 숫자: {report['bad_numbers']}")
    if report["bad_names"]:
        lines.append(f"- 도구 결과에 없는 이름: {report['bad_names']}")
    if report["risky"]:
        lines.append(f"- 도구가 주지 않는 정보를 단정함: {report['risky']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Context: what the conversation knows (latest search / browse results)
# ---------------------------------------------------------------------------
class ChatContext:
    def __init__(self, school_name: str, days: int, search: dict | None = None, explore: dict | None = None):
        self.school_name = school_name
        self.days = days
        self.search = search
        self.explore = explore
        self.place_hits: dict | None = None  # last search_places, for the map

    def latest(self) -> dict | None:
        return self.search or self.explore

    def school(self) -> dict | None:
        res = self.latest()
        return res["school"] if res else None

    def zones(self) -> dict[str, dict]:
        merged: dict[str, dict] = {}
        for res in (self.explore, self.search):
            if res:
                merged.update(res["zone_evaluations"])
        return merged

    def status(self) -> dict[str, str]:
        """zone_id -> pass/fail text in the latest search."""
        if not self.search:
            return {}
        rs, results = self.search["relaxation_state"], self.search["track_results"]
        chosen = rs.get("chosen_track") or "base"
        res = results.get(chosen, {"passed": [], "failed": {}})
        out = {z: "조건 통과" for z in res["passed"]}
        out.update({z: "탈락: " + ", ".join(r["text"] for r in reasons) for z, reasons in res["failed"].items()})
        return out

    def ranks(self) -> dict[str, int]:
        if not self.search:
            return {}
        return {r["zone_id"]: r["rank"] for r in self.search.get("top3_recommendations", [])}

    def resolve(self, names: list[str] | None) -> tuple[list[dict], list[str]]:
        zones = self.zones()
        if not names:
            return list(zones.values()), []
        found, missing = [], []
        for raw in names:
            key = raw.strip().strip("「」")
            hit = zones.get(key) or next(
                (m for m in zones.values() if key and (key in m["name"] or m["name"] in key or key == m["dong"])), None
            )
            if hit and hit not in found:
                found.append(hit)
            elif not hit:
                missing.append(raw)
        return found, missing


def commute_basis(m: dict) -> str:
    if m["commute_mode"] == "walk":
        return "도보 거리로 계산"
    return "추정값 (ODsay 키 없음)" if m["sources"].get("commute") == "synthetic" else "ODsay 대중교통 실측"


def zone_fact(m: dict, status: str | None = None, rank: int | None = None) -> dict:
    r = m["rent"]
    n = r.get("n", 0)
    reliable = n >= MIN_RELIABLE_SAMPLES
    market_src = m["sources"].get("market", {})
    fact = {
        "구역": f"「{m['name']}」",
        "zone_id": m["zone_id"],
        "법정동": m["dong"],
        "환산월세 중앙값": fmt_man(m["rent_median"]) if reliable else f"신뢰 불가 (실거래 {n}건)",
        "환산월세 사분위 범위": f"{fmt_man(r['p25'])}~{fmt_man(r['p75'])}" if reliable else "-",
        "실거래 표본": f"{n}건 (최근 {m['rent_window_months']}개월, 전용 {m['rent_max_area']:.0f}㎡ 이하)",
        "시세 데이터": "가상 데이터" if market_src.get("synthetic") else "국토부 전월세 실거래",
        "월 통학 교통비": fmt_man(m["commute_cost"]["cost_krw"]),
        "실질 월 주거비": fmt_man(m["effective_cost"]) if reliable and m["effective_cost"] is not None else "-",
        "편도 통학": f"{m['commute_min']}분 ({'도보' if m['commute_mode'] == 'walk' else '대중교통'})",
        "통학 근거": commute_basis(m),
        "한 달 총 통학 시간": f"{m['commute_hours_month']:.1f}시간",
        "150m 내 소음시설": f"{sum(m['noise_counts'].values())}곳 ("
        + ", ".join(f"{k} {v}곳" for k, v in m["noise_counts"].items() if v) + ")",
        "정숙성 점수": f"{m['scores']['quietness']:.0f}점",
        "400m 내 편의점·음식점·카페": "·".join(f"{v}곳" for v in m["amenity_counts"].values()),
        "주변 장소": {
            kw: (f"최근접 {e['nearest_m']}m, 500m 내 {e['count']}곳" if e.get("nearest_m") is not None else "800m 내 없음")
            for kw, e in m.get("places", {}).items()
        },
        "종합 점수": f"{m['composite']:.1f}점",
    }
    if m.get("archetype"):
        fact["유형"] = m["archetype"]["label"]
    if status:
        fact["검색 조건 결과"] = status
    if rank:
        fact["추천 순위"] = f"{rank}위"
    return fact


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------
# Tools (closures over the context)
# ---------------------------------------------------------------------------
class RequiredPlaceArg(BaseModel):
    keyword: str = Field(description="카카오 장소 키워드, 예: 헬스장")
    max_walk_min: int = Field(description="허용 도보 시간(분). 말하지 않았으면 0")


class ZoneArgs(BaseModel):
    zones: list[str] = Field(default_factory=list, description="구역 이름이나 zone_id. 비우면 전체")


class PlaceArgs(BaseModel):
    keyword: str = Field(description="찾을 장소 키워드 (카카오맵 검색어), 예: 헬스장, 코인빨래방, 스타벅스")
    zones: list[str] = Field(default_factory=list, description="구역 이름이나 zone_id. 비우면 전체. '학교'도 가능")
    radius_m: int = Field(default=500, description="구역 중심에서 반경(m), 100~2000. 도보 N분이면 N*75")


class CompareArgs(BaseModel):
    zone_a: str
    zone_b: str


class SearchArgs(BaseModel):
    max_budget_man: float = Field(description="환산월세 상한, 만 원 단위")
    max_commute_min: int = Field(description="최대 편도 통학 시간(분)")
    lifestyle_text: str = Field(default="", description="생활 성향 자유 텍스트 (소음 민감 등)")
    required_places: list[RequiredPlaceArg] = Field(default_factory=list, description="반드시 가까이 있어야 하는 장소")


def make_tools(ctx: ChatContext) -> list[StructuredTool]:
    def ensure_results() -> None:
        if not ctx.latest():
            emit("Tool", "대화에 쓸 결과가 없어 주변 생활권부터 조사합니다", "tool")
            ctx.explore = run_explore(
                {"school_name": ctx.school_name, "commute_days_per_week": ctx.days, "lifestyle_text": ""},
                on_event=lambda ev: emit(ev["agent"], ev["msg"], ev["level"]),
                save=False,
            )

    def get_zone_facts(zones: list[str] | None = None) -> str:
        ensure_results()
        found, missing = ctx.resolve(zones)
        status, ranks = ctx.status(), ctx.ranks()
        emit("Tool", f"get_zone_facts → 구역 {len(found)}곳 사실 조회 (국토부·카카오·Python 계산값)", "tool")
        return _dump(
            {
                "학교": f"「{ctx.school()['name']}」",
                "구역": [zone_fact(m, status.get(m["zone_id"]), ranks.get(m["zone_id"])) for m in found],
                "찾지 못한 구역": missing,
            }
        )

    def search_places(keyword: str, zones: list[str] | None = None, radius_m: int = 500) -> str:
        ensure_results()
        radius = int(max(100, min(2000, radius_m)))
        school = ctx.school()
        targets, missing = [], []
        names = zones or []
        if any(n.strip() in ("학교", "캠퍼스", school["name"]) for n in names):
            targets.append({"zone_id": "school", "name": school["name"], "lat": school["lat"], "lng": school["lng"]})
            names = [n for n in names if n.strip() not in ("학교", "캠퍼스", school["name"])]
        if names or not targets:
            found, missing = ctx.resolve(names)
            targets += found
        rows, hits, sources = [], [], {}
        for z in targets:
            payload, source, error = kakao.search_keyword(keyword, z["lat"], z["lng"], radius)
            sources[source] = sources.get(source, 0) + 1
            places = [p for p in (payload or {}).get("places", []) if p.get("distance_m") is not None and p["distance_m"] <= radius]
            total = (payload or {}).get("total_count", 0)
            rows.append(
                {
                    "구역": f"「{z['name']}」",
                    "반경": f"{radius}m (도보 약 {round(radius / WALK_M_PER_MIN)}분)",
                    "찾은 개수": f"{total}곳",
                    "가까운 순": [
                        f"「{p['name']}」 {p['distance_m']}m" + (f" ({p['address']})" if p.get("address") else "")
                        for p in places[:5]
                    ],
                    "오류": error,
                }
            )
            hits += [{**p, "zone": z["name"]} for p in places[:15]]
        ctx.place_hits = {"keyword": keyword, "radius": radius, "zone_ids": [z["zone_id"] for z in targets], "places": hits}
        emit(
            "Tool",
            f"search_places('{keyword}', 반경 {radius}m) → 카카오 로컬로 {len(targets)}개 구역 검색, 실제 장소 {len(hits)}곳 확인",
            "tool",
            sources=sources,
        )
        return _dump(
            {
                "검색어": keyword,
                "출처": "카카오 로컬 키워드 검색 (실제 등록 장소, 거리는 구역 중심 기준 직선거리)",
                "결과": rows,
                "찾지 못한 구역": missing,
                "참고": "영업시간·이용료·리뷰는 이 데이터에 없음",
            }
        )

    def compare_zones(zone_a: str, zone_b: str) -> str:
        ensure_results()
        (found, missing) = ctx.resolve([zone_a, zone_b])
        if len(found) < 2:
            return _dump({"오류": "두 구역을 모두 찾지 못함", "찾지 못한 구역": missing})
        a, b = found[0], found[1]
        d = tradeoff(a, b)
        emit("Tool", f"compare_zones → 「{a['name']}」 vs 「{b['name']}」 차이를 Python으로 계산", "tool")
        cheaper = "저렴" if d["effective_diff"] < 0 else "비쌈"
        return _dump(
            {
                "A": f"「{a['name']}」",
                "B": f"「{b['name']}」",
                "실질 월 주거비": f"A {fmt_man(a['effective_cost'])} / B {fmt_man(b['effective_cost'])} → A가 {fmt_man(abs(d['effective_diff']))} {cheaper}",
                "환산월세 중앙값": f"A {fmt_man(a['rent_median'])} / B {fmt_man(b['rent_median'])}",
                "월 통학 교통비": f"A {fmt_man(a['commute_cost']['cost_krw'])} / B {fmt_man(b['commute_cost']['cost_krw'])}",
                "편도 통학": f"A {a['commute_min']}분 / B {b['commute_min']}분",
                "한 달 총 통학 시간 차이": f"A가 {abs(d['hours_diff']):.1f}시간 {'더' if d['hours_diff'] > 0 else '덜'}",
                "150m 내 소음시설": f"A {sum(a['noise_counts'].values())}곳 / B {sum(b['noise_counts'].values())}곳",
                "정숙성 점수": f"A {a['scores']['quietness']:.0f}점 / B {b['scores']['quietness']:.0f}점",
                "실거래 표본": f"A {a['rent'].get('n', 0)}건 / B {b['rent'].get('n', 0)}건",
            }
        )

    def run_search(
        max_budget_man: float,
        max_commute_min: int,
        lifestyle_text: str = "",
        required_places: list[RequiredPlaceArg] | None = None,
    ) -> str:
        req_places = []
        for rp in required_places or []:
            rp = rp if isinstance(rp, dict) else rp.model_dump()
            minutes = int(rp.get("max_walk_min") or 0)
            req_places.append({"keyword": rp["keyword"], "max_m": int(max(100, min(800, minutes * WALK_M_PER_MIN))) if minutes else 500})
        emit(
            "Tool",
            f"run_search → 예산 {max_budget_man:g}만 원, 통학 {max_commute_min}분"
            + "".join(f", {r['keyword']} {r['max_m']}m" for r in req_places)
            + " 조건으로 에이전트 검색 실행",
            "tool",
        )
        request = {
            "school_name": ctx.school_name,
            "commute_days_per_week": ctx.days,
            "max_budget_krw": int(max_budget_man * 10_000),
            "max_commute_min": int(max_commute_min),
            "lifestyle_text": lifestyle_text,
        }
        if req_places:
            request["required_places_override"] = req_places
        final = run(request, on_event=lambda ev: emit(ev["agent"], ev["msg"], ev["level"]), save=False)
        ctx.search = final
        rs, results = final["relaxation_state"], final["track_results"]
        status = ctx.status()
        base = results["base"]
        return _dump(
            {
                "검색 조건": {
                    "환산월세 상한": fmt_man(request["max_budget_krw"]),
                    "편도 통학": f"{max_commute_min}분",
                    "필수 장소": [f"{r['keyword']} {r['max_m']}m 이내" for r in final["user_profile"]["required_places"]],
                },
                "원래 조건 통과": f"{len(base['passed'])}/{base['evaluated']}곳",
                "완화 과정": [
                    f"{tr['label']}: 통과 {len(results.get(tr['id'], {}).get('passed', []))}곳" for tr in rs["tracks"] if tr["id"] != "base"
                ],
                "채택 트랙": final["report"]["chosen_track"]["label"],
                "Top 3": [zone_fact(r, status.get(r["zone_id"]), r["rank"]) for r in final["top3_recommendations"]],
            }
        )

    def run_browse() -> str:
        emit("Tool", "run_browse → 조건 없이 주변 생활권 전체 조사", "tool")
        ctx.explore = run_explore(
            {"school_name": ctx.school_name, "commute_days_per_week": ctx.days, "lifestyle_text": ""},
            on_event=lambda ev: emit(ev["agent"], ev["msg"], ev["level"]),
            save=False,
        )
        return _dump({"구역": [zone_fact(m) for m in ctx.explore["zone_evaluations"].values()]})

    return [
        StructuredTool.from_function(get_zone_facts, name="get_zone_facts", args_schema=ZoneArgs,
                                     description="구역별 확인된 사실: 실거래 환산월세, 통학, 소음, 상권, 주변 장소, 검색 조건 통과 여부·탈락 사유"),
        StructuredTool.from_function(search_places, name="search_places", args_schema=PlaceArgs,
                                     description="카카오 로컬로 구역(또는 학교) 반경 안의 실제 장소를 찾는다: 상호, 직선거리, 주소, 개수"),
        StructuredTool.from_function(compare_zones, name="compare_zones", args_schema=CompareArgs,
                                     description="두 구역의 돈·시간·소음 차이를 Python으로 계산한다"),
        StructuredTool.from_function(run_search, name="run_search", args_schema=SearchArgs,
                                     description="조건을 바꿔 전체 에이전트 검색(병렬 조사, Loop B 완화)을 다시 실행하고 Top 3를 돌려준다"),
        StructuredTool.from_function(run_browse, name="run_browse",
                                     description="조건 없이 학교 주변 생활권 전체를 다시 조사한다"),
    ]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class ChatState(MessagesState):
    rewrites: int
    verification: dict


def build_chat_graph(ctx: ChatContext):
    tools = make_tools(ctx)
    llm = get_llm("large")
    if llm is None:
        raise RuntimeError("대화 기능에는 OPENAI_API_KEY가 필요합니다.")
    llm = llm.bind_tools(tools)

    def agent(state: ChatState) -> dict:
        t = Tracer("Chat")
        system = SystemMessage(SYSTEM.format(school=ctx.school_name, days=ctx.days))
        resp = llm.invoke([system, *state["messages"]])
        if resp.tool_calls:
            for tc in resp.tool_calls:
                args = ", ".join(f"{k}={v}" for k, v in tc["args"].items())
                t(f"도구 호출 계획: {tc['name']}({args})", "decision")
        else:
            t("답변 초안 작성 → 검증기로 전달", "info")
        return {"messages": [resp]}

    def verifier(state: ChatState) -> dict:
        t = Tracer("Verifier")
        draft = state["messages"][-1]
        facts = "\n".join(m.content for m in state["messages"] if isinstance(m, ToolMessage))
        # the user's own words may be quoted back; the verifier's notes may not
        users = "\n".join(
            m.content for m in state["messages"] if isinstance(m, HumanMessage) and not m.content.startswith("[검증기]")
        )
        report = verify(draft.content, facts, users)
        rewrites = state.get("rewrites", 0)
        if report["ok"]:
            t(f"검증 통과: 숫자 {report['numbers_checked']}개·이름 {report['names_checked']}개가 모두 도구 결과와 일치", "decision")
            return {"verification": {**report, "rewrites": rewrites, "fallback": False}}
        if rewrites < MAX_REWRITES:
            t(f"검증 실패 → 재작성 요청 #{rewrites + 1}: {problems_text(report)}", "reflect")
            return {
                "messages": [HumanMessage(FEEDBACK.format(problems=problems_text(report)))],
                "rewrites": rewrites + 1,
                "verification": report,
            }
        t("재작성 한도 도달 → 도구로 확인된 사실만 표시", "warn")
        fallback = (
            "검증을 통과한 답을 만들지 못해, 지어낸 내용이 섞이지 않도록 답을 보류합니다. "
            "아래 '근거 보기'에 도구로 확인된 사실만 그대로 남겨 두었어요."
        )
        return {"messages": [AIMessage(fallback)], "verification": {**report, "rewrites": rewrites, "fallback": True}}

    def after_agent(state: ChatState) -> str:
        return "tools" if state["messages"][-1].tool_calls else "verifier"

    def after_verifier(state: ChatState) -> str:
        return "agent" if isinstance(state["messages"][-1], HumanMessage) else END

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_node("verifier", verifier)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "verifier"])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verifier", after_verifier, ["agent", END])
    return g.compile()


def chat_turn(ctx: ChatContext, history: list, user_text: str, on_event: Callable[[dict], None] | None = None) -> dict:
    """Run one user turn. Returns {"messages": full history, "answer", "verification", "tools"}."""
    graph = build_chat_graph(ctx)
    start = len(history)
    final: dict = {}
    for mode, chunk in graph.stream(
        {"messages": [*history, HumanMessage(user_text)], "rewrites": 0, "verification": {}},
        stream_mode=["custom", "values"],
        config={"recursion_limit": 40},
    ):
        if mode == "custom" and on_event and "trace" in chunk:
            on_event(chunk["trace"])
        elif mode == "values":
            final = chunk
    messages = final["messages"]
    new = messages[start:]
    calls = {}
    for m in new:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                calls[tc["id"]] = tc
    tools_used = [
        {"name": m.name, "args": calls.get(m.tool_call_id, {}).get("args", {}), "output": m.content}
        for m in new
        if isinstance(m, ToolMessage)
    ]
    # keep the verifier's notes and rejected drafts out of the history the next turn sees
    answer = messages[-1].content
    clean = [*history, HumanMessage(user_text)]
    clean += [m for m in new[1:] if isinstance(m, ToolMessage) or (isinstance(m, AIMessage) and m.tool_calls)]
    clean.append(AIMessage(answer))
    return {"messages": clean, "answer": answer, "verification": final.get("verification", {}), "tools": tools_used}
