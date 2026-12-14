"""SpotFit AI dashboard (Streamlit).

    uv run streamlit run app.py

One flow in two steps:
    ① 둘러보기   no conditions: every zone around the school (rent, commute time and cost,
                 noise, amenities), archetypes, places on the map; like a few zones ->
                 inferred budget / commute / quietness
    ② 조건 걸기  conditions added one at a time (typed or one click); zones that break one
                 drop out with the reason; under 2 left, the critic's relaxations (Loop B)
                 are offered; then the agent search (Planner -> workers -> Scorer -> Critic
                 -> Synthesizer) writes the Top 3 report for those conditions
A student who already knows their conditions can skip straight to step ②, and the demo
scenarios (Loop B) are loaded from 실행 설정.
Right column: live agent trace for the current step.
"""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from spotfit import filters, trace, zones
from spotfit.config import MIN_PASSED_ZONES, MIN_RELIABLE_SAMPLES, RADIUS_M, REQUIRED_PLACE_M, WALK_M_PER_MIN, settings
from spotfit.explore import BASE_WEIGHTS, DIM_LABEL, DIMS, dim_scores, infer_preferences
from spotfit.runner import PRESENTATION_REQUEST, run, run_explore
from spotfit.scoring import AXIS_LABEL, composite, fmt_man, place_status
from spotfit.ui_charts import RANK_COLOR, cost_bars, emoji, explore_map, radar, zone_map

st.set_page_config(page_title="SpotFit AI", page_icon="🏠", layout="wide")

CSS = """
<style>
.block-container {padding-top: 3.4rem; padding-bottom: 2rem;}
.sf-title {font-size: 1.9rem; font-weight: 700; margin: 0; line-height:1.2;}
.sf-sub {color:#666; margin: 2px 0 10px 0;}
.sf-chip {display:inline-block; padding:2px 9px; margin:0 6px 4px 0; border-radius:999px;
          font-size:0.78rem; background:#f1f3f5; color:#333; border:1px solid #e3e6ea;}
.sf-chip.on {background:#eaf3fd; border-color:#cce3fd; color:#1757ac;}
.sf-chip.off {background:#fafafa; color:#999;}
.sf-chip.like {background:#fdecef; border-color:#f7c6d0; color:#9d1c3b;}
.sf-trace {height: 640px; overflow-y: auto; display:flex; flex-direction:column-reverse;
           border:1px solid #e7e7e7; border-radius:10px; background:#fbfbfc; padding:8px 10px;}
.sf-ev {font-size:0.82rem; line-height:1.38; padding:5px 8px; margin:3px 0; border-radius:6px;
        border-left:3px solid transparent; background:#fff;}
.sf-ev .ag {display:inline-block; min-width:86px; font-weight:600; color:#444; font-size:0.74rem;}
.sf-ev.reflect {border-left-color:#6a4ce2; background:#f4f1fe; font-weight:600;}
.sf-ev.warn {border-left-color:#f2a600; background:#fff8e6;}
.sf-ev.decision {border-left-color:#008a17; background:#effaf1; font-weight:600;}
.sf-ev.result {border-left-color:#257de0;}
.sf-ev.tool {border-left-color:#c2c2c2;}
.sf-stages {display:flex; gap:6px; flex-wrap:wrap; margin:4px 0 8px 0;}
.sf-stage {padding:3px 10px; border-radius:999px; font-size:0.78rem; background:#f1f3f5; color:#888;}
.sf-stage.done {background:#eaf3fd; color:#1757ac;}
.sf-stage.now {background:#257de0; color:#fff; font-weight:600;}
.sf-card {border:1px solid #e7e7e7; border-radius:12px; padding:12px 13px; background:#fff; height:100%;}
.sf-rank {font-size:0.8rem; color:#666; font-weight:600;}
.sf-dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}
.sf-name {font-size:1.02rem; font-weight:700; margin:2px 0 0 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.sf-dong {font-size:0.74rem; color:#888;}
.sf-score {font-size:1.9rem; font-weight:700; margin:4px 0 2px 0;}
.sf-score span {font-size:0.85rem; color:#666; font-weight:500; margin-left:3px;}
.sf-status {font-size:0.74rem; padding:2px 7px; border-radius:6px; display:inline-block; margin-bottom:4px;}
.sf-status.ok {background:#effaf1; color:#006c10;}
.sf-status.near {background:#fff6e0; color:#7a5200;}
.sf-kv {width:100%; border-collapse:collapse; margin:4px 0 6px 0;}
.sf-kv td {padding:3px 0; border-bottom:1px solid #f0f0f0; vertical-align:top;}
.sf-kv td:first-child {font-size:0.74rem; color:#666; white-space:nowrap; padding-right:6px;}
.sf-kv td:last-child {font-size:0.84rem; text-align:right; font-variant-numeric: tabular-nums;}
.sf-kv small {display:block; font-size:0.7rem; color:#888;}
.sf-pc {font-size:0.76rem; margin:2px 0;}
.sf-ev-line {font-size:0.72rem; color:#777; margin-top:6px;}
.sf-src {font-weight:700;}
.sf-src.synthetic {color:#b45309;}
.sf-links a {font-size:0.8rem; margin-right:10px;}
.sf-report {border-left:4px solid #257de0; background:#f7fafe; padding:12px 16px; border-radius:6px; line-height:1.6;}
.sf-arch {display:inline-block; font-size:0.74rem; font-weight:600; padding:1px 8px; border-radius:999px;
          background:#f1f3f5; color:#333; margin-bottom:3px;}
.sf-pref {font-size:0.92rem; line-height:1.55;}
.sf-grid {display:grid; grid-template-columns:1fr 1fr; gap:7px 10px; margin:6px 0 6px 0;}
.sf-cell .l {font-size:0.68rem; color:#777;}
.sf-cell .v {font-size:0.92rem; font-weight:600; line-height:1.25;}
.sf-cell .s {font-size:0.66rem; color:#888; line-height:1.25;}
.sf-cell .v.bad {color:#9d1c3b;}
.sf-steps {display:flex; align-items:center; gap:6px; margin:0 0 6px 0; font-size:0.84rem;}
.sf-step {padding:3px 10px; border-radius:999px; background:#f1f3f5; color:#888;}
.sf-step.on {background:#257de0; color:#fff; font-weight:600;}
.sf-steps .arrow {color:#bbb;}
.sf-arrow {color:#aaa; margin:0 6px 0 0; font-size:0.85rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BROWSE, SEARCH = "① 둘러보기", "② 조건 걸기"
DATA_MODES = ["auto", "offline", "refresh", "mock"]
STAGES = {BROWSE: ["Planner", "Workers", "Profiler"], SEARCH: ["Planner", "Workers", "Scorer", "Critic", "Synthesizer"]}
WORKER_AGENTS = {"Market", "Commute", "Commercial"}
SOURCE_LABEL = {"live": "실시간 API", "cache": "API 캐시", "synthetic": "SYNTHETIC", "computed": "계산"}
# Presentation scenarios (실행 설정), 중앙대 다빈치캠퍼스.
# "불가능" = PRESENTATION_REQUEST: no zone passes -> critic relaxation (Loop B)
# Order matters for the step ② funnel (real Kakao/MOLIT/ODsay data, 2026-12-14): 헬스장 8→7
# (건지리: no gym within 800 m), 통학 15분 7→2 (bus zones), 예산 38만 2→0 (both 원룸촌 40.6만).
# See docs/demo_scenario_anseong.md.
DEMO_CONDITIONS = {
    "불가능": [
        {"type": "place", "keyword": "헬스장", "max_m": REQUIRED_PLACE_M, "text": "헬스장 필수"},
        {"type": "commute", "value": PRESENTATION_REQUEST["max_commute_min"], "text": "통학 15분 이내"},
        {"type": "budget", "value": PRESENTATION_REQUEST["max_budget_krw"], "text": "예산 38만"},
    ],
    "여유": [
        {"type": "budget", "value": 500_000},
        {"type": "commute", "value": 25},
    ],
}
CONDITION_ICON = {"budget": "💰", "commute": "🚌", "quiet": "🌙"}

ss = st.session_state

# ---------------------------------------------------------------------------
# Session defaults. Widgets that are hidden in the other mode would lose their
# value, so every persistent key is re-assigned at the top of each run.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "ui_mode": BROWSE,
    "in_school": PRESENTATION_REQUEST["school_name"],
    "in_days": PRESENTATION_REQUEST["commute_days_per_week"],
    "ex_text": "",
    "ex_dim": "cost",
    "ex_layers": [],
    "ex_noise": False,
    "ex_focus": False,
    "sr_layers": [],
    "sr_noise": False,
    "set_mode": settings.data_mode if settings.data_mode in DATA_MODES else "auto",
    "set_llm": settings.use_llm != "off" and bool(settings.openai_key),
    "set_delay": 0.25,
}
for key, value in DEFAULTS.items():
    ss.setdefault(key, value)
for key in list(ss.keys()):
    if key in DEFAULTS or str(key).startswith("like_"):
        ss[key] = ss[key]
ss.setdefault("conds", [])  # step ② conditions, in the order they were added
ss.setdefault("sr_view", "filter")  # step ②: "filter" (conditions) | "result" (agent search)


def go_to(step: str) -> None:
    ss.ui_mode = step
    ss.scroll_top = True


def start_conditions(conds: list[dict], preference: dict | None = None) -> None:
    ss.conds = [dict(c) for c in conds]
    ss.pref_override = preference
    ss.result = None
    ss.sr_view = "filter"
    go_to(SEARCH)


def load_scenario(name: str) -> None:
    """Presentation scenarios (실행 설정): step ② with the scenario's conditions."""
    ss.in_school = PRESENTATION_REQUEST["school_name"]
    ss.in_days = PRESENTATION_REQUEST["commute_days_per_week"]
    start_conditions([{**c, "source": "데모"} for c in DEMO_CONDITIONS[name]])


def apply_preferences(pref: dict, required: list[dict]) -> None:
    """Like basket -> step ② starting from the inferred conditions, one chip each."""
    conds = [
        {"type": "budget", "value": pref["max_budget_krw"], "source": "찜 추론"},
        {"type": "commute", "value": pref["max_commute_min"], "source": "찜 추론"},
    ]
    if pref["min_quietness"]:
        conds.append({"type": "quiet", "value": pref["min_quietness"], "source": "찜 추론"})
    conds += [{"type": "place", "keyword": r["keyword"], "max_m": r["max_m"], "source": "둘러보기 입력"} for r in required]
    start_conditions(conds, {"weights": pref["weights"], "note": pref["summary"], "names": pref["liked_names"]})


def clear_preferences() -> None:
    ss.pref_override = None


def note(kind: str, text: str) -> None:
    ss.cond_msg = (kind, text)


def bring_browse_places(res: dict | None) -> None:
    """① → ②: places the student stated in ①'s '같이 볼 장소·조건' (e.g. '헬스장 도보 10분 이내')
    become step ② conditions, unless ② already has a condition for that place."""
    if not res:
        return
    new = [
        {"type": "place", "keyword": r["keyword"], "max_m": r["max_m"], "source": "둘러보기 입력"}
        for r in res["explore"].get("required", [])
    ]
    new = [c for c in new if not any(filters.same_slot(c, old) for old in ss.conds)]
    if new:
        ss.conds = [*ss.conds, *new]
        note("ok", "①에서 적은 조건을 가져왔어요: " + ", ".join(filters.label(c) for c in new))


def enter_conditions() -> None:
    bring_browse_places(ss.get("explore_result"))
    go_to(SEARCH)


def add_typed_condition() -> None:
    text = (ss.get("cond_input") or "").strip()
    if not text:
        return
    ex = ss.get("explore_result")
    res = filters.interpret(text, ex["explore"]["keywords"] if ex else [])
    new, cannot = res["conditions"], res["unsupported"]
    if not new:
        hint = " · ".join(cannot) if cannot else (
            f"'{text}'에서 확인할 수 있는 조건을 찾지 못했어요. 숫자를 붙여 주세요 "
            "(예: 통학 20분 · 예산 45만 · 대형마트 도보 20분 · 밤에 조용한 곳)"
        )
        note("warn", hint + (" → 카드의 매물 링크에서 직접 확인해 주세요." if cannot else ""))
        return
    source = "AI 해석" if res["method"] == "llm" else "입력"
    ss.conds, notes = filters.merge(ss.conds, [{**c, "source": source} for c in new])
    msg = " · ".join(notes) + (" (규칙에 없는 표현이라 AI가 해석했어요. 칩을 확인하고 틀리면 ✕)" if source == "AI 해석" else "")
    if cannot:
        msg += " / 확인 불가: " + " · ".join(cannot)
    note("ok", msg)


def add_condition(c: dict) -> None:
    ss.conds, notes = filters.merge(ss.conds, [dict(c)])
    note("ok", " · ".join(notes))


def remove_condition(i: int) -> None:
    note("ok", f"{filters.label(ss.conds[i])} 조건을 뺐어요")
    ss.conds = ss.conds[:i] + ss.conds[i + 1 :]


def use_conditions(conds: list[dict], what: str) -> None:
    ss.conds = [dict(c) for c in conds]
    note("ok", f"Critic 완화안 적용: {what}")


def request_search() -> None:
    ss.autorun = True


def show_conditions() -> None:
    ss.sr_view = "filter"
    ss.scroll_top = True


def chip(text: str, kind: str = "") -> str:
    return f'<span class="sf-chip {kind}">{html.escape(text)}</span>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def step_nav(current: str) -> str:
    pills = [f'<span class="sf-step{" on" if s == current else ""}">{html.escape(s)}</span>' for s in (BROWSE, SEARCH)]
    return f'<div class="sf-steps">{pills[0]}<span class="arrow">→</span>{pills[1]}</div>'


with st.sidebar:
    mode = ss.ui_mode
    st.markdown(step_nav(mode), unsafe_allow_html=True)
    go_explore = go_search = False
    pool_help = f"zone pool: {', '.join(zones.school_names())} (다른 학교는 카카오 키로 자동 탐색)"
    if mode == BROWSE:
        st.subheader("생활권 둘러보기")
        st.caption("조건 없이 학교 주변 동네를 먼저 비교해 보세요. 마음에 드는 곳을 찜하면 에이전트가 선호를 읽어 냅니다.")
        st.text_input("학교", key="in_school", help=pool_help)
        st.slider("주당 등교 횟수", 1, 6, key="in_days", help="월 교통비 계산에 사용")
        st.text_input(
            "같이 볼 장소·조건 (선택)",
            key="ex_text",
            placeholder="예: 헬스장 도보 5분 이내 필수, 코인빨래방",
            help="비워 두면 헬스장·스터디카페·코인빨래방·공원을 함께 보여줍니다",
        )
        go_explore = st.button("🗺️ 주변 생활권 둘러보기", type="primary", width="stretch")
        st.divider()
        if ss.get("explore_result"):
            st.caption("찜하지 않고 바로 조건을 걸어도 돼요.")
            st.button("② 조건 걸기로 →", on_click=enter_conditions, width="stretch")
        else:
            st.caption("예산·통학 조건을 이미 알고 있다면 바로 조건을 걸어도 돼요. 주변 상권 조사는 자동으로 먼저 합니다.")
            st.button("조건 바로 걸기 →", on_click=enter_conditions, width="stretch")
    else:
        st.button("← ① 둘러보기로", on_click=go_to, args=(BROWSE,), width="stretch")
        st.subheader("조건 걸기")
        st.caption(f"{ss.in_school} · 주 {ss.in_days}회 등교 (①에서 바꿀 수 있어요)")
        st.caption("조건을 하나씩 걸면 맞지 않는 상권이 사유와 함께 빠집니다. 조건은 ✕로 언제든 뺄 수 있어요.")
        po = ss.get("pref_override")
        if po:
            st.info(f"♥ 찜 기반 가중치로 순위를 매기는 중: {', '.join(po['names'])}", icon="🗺️")
            st.button("찜 기반 가중치 해제", on_click=clear_preferences, width="stretch")
        go_search = ss.pop("autorun", False) and bool(ss.get("explore_result"))
        # step ② filters the browsed zones: survey them first if that has not been done for this school
        go_explore = ss.get("explore_key") != (ss.in_school, ss.in_days)
    if go_explore or go_search:
        ss.scroll_top = True

    with st.expander("실행 설정", expanded=False):
        st.radio(
            "데이터 모드", DATA_MODES, key="set_mode", horizontal=True,
            help="auto: 캐시→API / offline: 캐시만(발표용) / refresh: API 재호출 / mock: 전부 synthetic",
        )
        st.toggle("LLM 사용 (Planner·Synthesizer)", key="set_llm", disabled=not settings.openai_key)
        st.slider("Fake-Live 속도 (이벤트당 초)", 0.0, 0.8, step=0.05, key="set_delay")
        st.caption("발표용 시나리오 (② 조건 걸기에 조건을 채움)")
        c1, c2 = st.columns(2)
        c1.button("데모: 불가능 조건", on_click=load_scenario, args=("불가능",), width="stretch", help="남은 상권 0곳 → Critic 완화안 · Loop B 시연")
        c2.button("예시: 여유 조건", on_click=load_scenario, args=("여유",), width="stretch")


# ---------------------------------------------------------------------------
# Header + trace column
# ---------------------------------------------------------------------------
keys = settings.key_status()
st.markdown(
    '<div class="sf-title">SpotFit AI</div><div class="sf-sub">Preference-First 자취 생활권 탐색 멀티 에이전트 · '
    "Planning → Parallel Evaluation → Dual Reflection → Deterministic Math → Trade-off Synthesis</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "".join(
        chip(f"{name} {'✓' if keys[k] else '✗'}", "on" if keys[k] else "off")
        for k, name in [("kakao", "Kakao Local"), ("molit", "국토부 실거래가"), ("odsay", "ODsay"), ("openai", "OpenAI")]
    )
    + chip(f"mode: {ss.set_mode}")
    + chip(f"LLM {'on' if ss.set_llm and settings.openai_key else 'off'}"),
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="large")
if ss.pop("scroll_top", False):
    # Streamlit keeps the scroll offset across reruns: a new step or a new run starts at the top
    ss.scroll_nonce = ss.get("scroll_nonce", 0) + 1
    with left:
        st.html(
            f"<script>/* {ss.scroll_nonce} */"
            "(document.querySelector('[data-testid=\"stMain\"]') || document.scrollingElement).scrollTo(0, 0);</script>",
            unsafe_allow_javascript=True,
        )
with right:
    st.markdown("##### Agent Trace · 실시간 협업 로그")
    stage_ph = st.empty()
    trace_ph = st.empty()


def render_trace(events: list[dict], stages: list[str]) -> None:
    rows = [
        f'<div class="sf-ev {ev["level"]}"><span class="ag">[{html.escape(ev["agent"])}]</span>{html.escape(ev["msg"])}</div>'
        for ev in events
    ]
    body = "".join(rows) or '<div class="sf-ev">왼쪽에서 실행하면 에이전트들의 작업이 여기에 실시간으로 표시됩니다.</div>'
    trace_ph.markdown(f'<div class="sf-trace"><div>{body}</div></div>', unsafe_allow_html=True)

    seen: list[str] = []
    for ev in events:
        stage = "Workers" if ev["agent"] in WORKER_AGENTS else ev["agent"]
        if stage in stages and (not seen or seen[-1] != stage):
            seen.append(stage)
    current = seen[-1] if seen else None
    finished = bool(events) and current == stages[-1]
    pills = []
    for s in stages:
        kind = "done" if s in seen and (finished or s != current) else ("now" if s == current else "")
        pills.append(f'<span class="sf-stage {kind}">{s}</span>')
    loop_a = sum("[Loop A]" in e["msg"] for e in events)
    pills.append(f'<span class="sf-stage {"done" if loop_a else ""}">Loop A ×{loop_a}</span>')
    if "Critic" in stages:
        loop_b = sum("Reflection #" in e["msg"] for e in events)
        pills.append(f'<span class="sf-stage {"done" if loop_b else ""}">Loop B ×{loop_b}</span>')
    stage_ph.markdown(f'<div class="sf-stages">{"".join(pills)}</div>', unsafe_allow_html=True)


def apply_data_settings() -> None:
    settings.data_mode = ss.set_mode
    settings.use_llm = "auto" if ss.set_llm else "off"


def execute(kind: str, fn, request: dict, stages: list[str]) -> dict | None:
    apply_data_settings()
    trace.set_delay(ss.set_delay)
    events: list[dict] = []

    def on_event(ev: dict) -> None:
        events.append(ev)
        render_trace(events, stages)

    result = None
    with left:
        with st.spinner("에이전트들이 생활권을 조사하는 중..."):
            try:
                result = fn(request, on_event=on_event)
            except Exception as exc:  # show, keep the app alive
                st.error(f"실행 실패: {type(exc).__name__}: {exc}")
    trace.set_delay(0)
    ss[f"events_{kind}"] = events
    return result


if go_explore:
    ss.explore_key = (ss.in_school, ss.in_days)
    request = {"school_name": ss.in_school, "commute_days_per_week": ss.in_days, "lifestyle_text": ss.ex_text}
    res = execute("browse", run_explore, request, STAGES[BROWSE])
    ss.explore_result = res
    if res:
        ss.ex_layers = list(res["explore"]["keywords"][:2])
        if mode == SEARCH:  # '조건 바로 걸기': the survey ran on entering ②, bring ①'s places along
            bring_browse_places(res)
elif go_search:
    ex = ss.explore_result
    request = filters.search_request(
        ss.conds, ex["zone_evaluations"], ss.in_school, ss.in_days, ex["explore"]["keywords"], ss.get("pref_override")
    )
    res = execute("search", run, request, STAGES[SEARCH])
    ss.result = res
    if res:
        ss.sr_view = "result"
        required = [r["keyword"] for r in res["user_profile"].get("required_places", [])]
        ss.sr_layers = required or list(res["user_profile"]["dynamic_keywords"][:2])
else:
    render_trace(ss.get("events_browse" if mode == BROWSE else "events_search", []), STAGES[mode])


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
def main_source(sources: dict) -> str:
    return max(sources, key=sources.get) if sources else "computed"


def synthetic_banner(meta: dict) -> None:
    sources = meta.get("api_sources", {})
    if sources.get("synthetic"):
        st.warning(
            f"API 응답 {sources['synthetic']}건이 SYNTHETIC(가상) 데이터입니다. 실제 시연 전 .env에 API 키를 넣고 "
            "`uv run warm_cache.py`로 실데이터 캐시를 채우세요.",
            icon="⚠️",
        )


def place_rows(m: dict, keywords: list[str]) -> str:
    rows = ""
    status = {s["keyword"]: s for s in m.get("required_status", [])}
    for kw in keywords:
        entry = m.get("places", {}).get(kw) or {}
        nearest = entry.get("nearest_m")
        st_ = status.get(kw)
        mark = "" if not st_ else (" ✓" if st_["ok"] else " ✗")
        if nearest is not None:
            value = f"{nearest}m{mark}<small>500m 내 {entry.get('count', 0)}곳</small>"
        else:
            value = f"없음{mark}<small>800m 이내</small>"
        rows += f"<tr><td>{emoji(kw)} {html.escape(kw)}</td><td>{value}</td></tr>"
    return rows


def link_html(m: dict, names=("다방", "카카오맵", "네이버 부동산")) -> str:
    from spotfit.agents.synthesizer import listing_links

    links = listing_links(m)
    return "".join(f'<a href="{links[k]}" target="_blank">{k} ↗</a>' for k in names if k in links)


# ---------------------------------------------------------------------------
# Browse mode
# ---------------------------------------------------------------------------
def _cell(label: str, value: str, sub: str = "", bad: bool = False) -> str:
    return (
        f'<div class="sf-cell"><div class="l">{label}</div><div class="v{" bad" if bad else ""}">{value}</div>'
        f'<div class="s">{sub}</div></div>'
    )


def browse_card(m: dict, keywords: list[str], required: list[dict] | None = None) -> str:
    """required: place conditions to mark ✓/✗ (step ②); default = the browse input's."""
    a, rent, cc = m["archetype"], m["rent"], m["commute_cost"]
    mode_txt = "도보" if m["commute_mode"] == "walk" else f"대중교통 · 환승 {m['transfers']}"
    src = main_source(m["sources"]["market"])
    if m["effective_cost"] is not None and rent.get("n", 0) >= MIN_RELIABLE_SAMPLES:
        cost = _cell("실질 월 주거비", fmt_man(m["effective_cost"]), f"환산월세 {m['rent_median'] / 1e4:.1f} + 교통 {cc['cost_krw'] / 1e4:.1f}만")
    elif m["effective_cost"] is not None:
        cost = _cell("실질 월 주거비", f"{fmt_man(m['effective_cost'])}?", f"실거래 {rent['n']}건뿐 · 신뢰 낮음", bad=True)
    else:
        cost = _cell("실질 월 주거비", "표본 없음", bad=True)
    cells = [
        cost,
        _cell("편도 통학", f"{m['commute_min']}분", mode_txt),
        _cell("150m 소음시설", f"{sum(m['noise_counts'].values())}곳", f"정숙성 {m['scores']['quietness']:.0f}점"),
        _cell("편의점·식당·카페", " · ".join(str(v) for v in m["amenity_counts"].values()), "400m 이내"),
    ]
    status = {s["keyword"]: s for s in (place_status(m, required) if required is not None else m.get("required_status", []))}
    for kw in keywords:
        entry = m.get("places", {}).get(kw) or {}
        nearest, st_ = entry.get("nearest_m"), status.get(kw)
        mark = "" if not st_ else (" ✓" if st_["ok"] else " ✗")
        value = f"{nearest}m{mark}" if nearest is not None else f"없음{mark}"
        sub = f"500m 내 {entry.get('count', 0)}곳" if nearest is not None else "800m 이내"
        cells.append(_cell(f"{emoji(kw)} {html.escape(kw)}", value, sub, bad=bool(st_ and not st_["ok"])))
    return f"""
<span class="sf-arch">{a['emoji']} {a['label']}</span>
<div class="sf-name">{html.escape(m['name'])}</div>
<div class="sf-dong">실거래 {rent.get('n', 0)}건 · {m['rent_window_months']}개월 · <span class="sf-src {src}">{SOURCE_LABEL.get(src, src)}</span></div>
<div class="sf-grid">{''.join(cells)}</div>
<div class="sf-links">{link_html(m, ("다방", "카카오맵"))}</div>"""


def render_browse(res: dict) -> None:
    metrics, ex, school = res["zone_evaluations"], res["explore"], res["school"]
    synthetic_banner(res["run_meta"])
    st.markdown(f"#### {school['name']} 주변 생활권 {len(metrics)}곳")
    st.markdown(
        "".join(chip(f"{label} {len(names)}곳") for label, names in ex["groups"].items())
        + chip(f"기준 시세(중앙값) {fmt_man(ex['budget_ref'])}"),
        unsafe_allow_html=True,
    )
    keywords = ex["keywords"]
    ss.ex_layers = [k for k in ss.ex_layers if k in keywords]
    c1, c2 = st.columns([1, 1])
    c1.radio("지도 색 기준", DIMS, format_func=DIM_LABEL.get, key="ex_dim", horizontal=True)
    c2.multiselect("지도에 표시할 장소", keywords, key="ex_layers", format_func=lambda k: f"{emoji(k)} {k}")
    liked = [zid for zid in metrics if ss.get(f"like_{zid}")]
    c3, c4 = st.columns([1, 1])
    c3.checkbox("소음시설 위치 보기 (150m)", key="ex_noise")
    c4.checkbox("찜한 동네 주변 장소만", key="ex_focus", disabled=not liked)
    focus = liked if (ss.ex_focus and liked) else None
    st.plotly_chart(
        explore_map(metrics, school, ss.ex_dim, set(liked), ss.ex_layers, ss.ex_noise, focus),
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": False},
    )
    st.caption("원 = 구역 중심 반경 500m · 보라 점 = 선택한 장소(카카오 로컬 실제 좌표) · 빨간 점 = 술집·노래방·PC방·모텔")

    pref = infer_preferences(liked, metrics, ss.in_days)
    with st.container(border=True):
        if not pref:
            st.markdown("**♥ 찜 바구니가 비어 있어요.** 아래 카드에서 마음에 드는 동네를 찜하면, 공통점을 분석해 검색 조건을 채워 드립니다.")
        else:
            st.markdown(
                f'<div class="sf-pref"><b>♥ 찜 {len(pref["liked"])}곳</b>: {html.escape(", ".join(pref["liked_names"]))}<br>'
                f"{html.escape(pref['summary'])}</div>",
                unsafe_allow_html=True,
            )
            req = ex.get("required") or []
            st.markdown(
                chip(f"예산(환산월세) ≤ {fmt_man(pref['max_budget_krw'])}", "like")
                + chip(f"편도 통학 ≤ {pref['max_commute_min']}분", "like")
                + chip(f"정숙성 ≥ {pref['min_quietness']}" if pref["min_quietness"] else "소음 조건 없음", "like")
                + "".join(chip(f"{emoji(r['keyword'])} {r['keyword']} ≤ {r['max_m']}m", "like") for r in req)
                + chip("가중치: " + pref["weights_text"]),
                unsafe_allow_html=True,
            )
            st.button("이 선호로 ② 조건 걸기 →", type="primary", on_click=apply_preferences, args=(pref, req))

    order = sorted(metrics.values(), key=lambda m: -dim_scores(m)[ss.ex_dim])
    st.markdown(f"##### 생활권 카드 · {DIM_LABEL[ss.ex_dim]} 좋은 순")
    cols = st.columns(3)
    for i, m in enumerate(order):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(browse_card(m, keywords), unsafe_allow_html=True)
                st.checkbox("♥ 찜하기", key=f"like_{m['zone_id']}")


# ---------------------------------------------------------------------------
# Search mode
# ---------------------------------------------------------------------------
def search_card(r: dict, keywords: list[str]) -> str:
    color = RANK_COLOR[r["rank"]]
    rent = r["rent"]
    if r["meets_constraints"]:
        status = '<span class="sf-status ok">✓ 하드 조건 충족</span>'
    else:
        status = '<span class="sf-status near">⚠ 조건 근접 · ' + html.escape(", ".join(x["text"] for x in r["fail_reasons"])) + "</span>"
    cc = r["commute_cost"]
    mode_txt = "도보" if r["commute_mode"] == "walk" else f"대중교통·환승 {r['transfers']}"
    src = main_source(r["sources"]["market"])
    pros = "".join(f'<div class="sf-pc">＋ {html.escape(p)}</div>' for p in r["pros"])
    cons = "".join(f'<div class="sf-pc">－ {html.escape(c)}</div>' for c in r["cons"])
    iqr = f"<small>IQR {rent['p25'] / 1e4:.1f}~{rent['p75'] / 1e4:.1f}만</small>" if rent.get("n") else ""
    return f"""
<div class="sf-card" style="border-top:4px solid {color}">
  <div class="sf-rank"><span class="sf-dot" style="background:{color}"></span>{r['rank']}위</div>
  <div class="sf-name">{html.escape(r['name'])}</div>
  <div class="sf-dong">{html.escape(r['dong'])} · 법정동코드 {r['lawd_cd']}</div>
  <div class="sf-score">{r['composite']:.1f}<span>점</span></div>
  {status}
  <table class="sf-kv">
    <tr><td>실질 월 주거비</td><td><b>{fmt_man(r['effective_cost'])}</b></td></tr>
    <tr><td>환산월세 중앙값</td><td>{fmt_man(r['rent_median'])} {iqr}</td></tr>
    <tr><td>월 교통비</td><td>{fmt_man(cc['cost_krw'])} <small>월 {cc['trips']}회{' · 정기권 상한' if cc['capped'] else ''}</small></td></tr>
    <tr><td>편도 통학</td><td>{r['commute_min']}분 <small>{mode_txt}</small></td></tr>
    <tr><td>월 통학 시간</td><td>{r['commute_hours_month']:.1f}시간</td></tr>
    {place_rows(r, keywords)}
  </table>
  {pros}{cons}
  <div class="sf-ev-line">근거: 실거래 {rent.get('n', 0)}건 · 최근 {r['rent_window_months']}개월 · ≤{r['rent_max_area']:.0f}㎡ ·
    <span class="sf-src {src}">{SOURCE_LABEL.get(src, src)}</span></div>
  <div class="sf-links">{link_html(r)}</div>
</div>"""


def zones_table(final: dict) -> pd.DataFrame:
    rs, results = final["relaxation_state"], final["track_results"]
    chosen = rs.get("chosen_track") or "base"
    rows = []
    for m in sorted(final["zone_evaluations"].values(), key=lambda m: -m["composite"]):
        s = m["scores"]
        rows.append(
            {
                "구역": m["name"],
                "법정동": m["dong"],
                "환산월세 중앙값(만)": round(m["rent_median"] / 1e4, 1) if m["rent_median"] else None,
                "표본(건)": m["rent"].get("n", 0),
                "기간(개월)": m["rent_window_months"],
                "월 교통비(만)": round(m["commute_cost"]["cost_krw"] / 1e4, 1),
                "실질 월 주거비(만)": round(m["effective_cost"] / 1e4, 1) if m["effective_cost"] else None,
                "편도(분)": m["commute_min"],
                **{AXIS_LABEL[k]: (round(v) if v is not None else None) for k, v in s.items()},
                **{f"{kw} 최근접(m)": (m["places"].get(kw) or {}).get("nearest_m") for kw in final["user_profile"]["dynamic_keywords"]},
                "종합": m["composite"],
                "원래 조건": "통과" if m["zone_id"] in results.get("base", {}).get("passed", []) else "탈락",
                "채택 트랙": "통과" if m["zone_id"] in results.get(chosen, {}).get("passed", []) else "탈락",
                "데이터": SOURCE_LABEL.get(main_source(m["sources"]["market"]), "-"),
            }
        )
    return pd.DataFrame(rows)


def tracks_table(final: dict) -> pd.DataFrame:
    rs, results = final["relaxation_state"], final["track_results"]
    rows = []
    for tr in rs["tracks"]:
        res = results.get(tr["id"], {"passed": [], "evaluated": 0})
        rows.append(
            {
                "라운드": tr["round"],
                "트랙": tr["label"],
                "완화 내용": ", ".join(r["text"] for r in tr["relaxations"]) or "-",
                "평가 구역": res["evaluated"],
                "통과": len(res["passed"]),
                "채택": "✓" if tr["id"] == rs.get("chosen_track") else "",
            }
        )
    return pd.DataFrame(rows)


def render_search(final: dict) -> None:
    recs, evals, profile = final["top3_recommendations"], final["zone_evaluations"], final["user_profile"]
    rs, report, meta = final["relaxation_state"], final["report"], final["run_meta"]
    synthetic_banner(meta)
    chosen = rs.get("chosen_track") or "base"
    if chosen != "base":
        st.info(f"**Loop B 발동** — {report['relaxation']}", icon="🔁")
    else:
        st.success(report["relaxation"], icon="✅")

    kw = profile["dynamic_keywords"]
    required = next(tr for tr in rs["tracks"] if tr["id"] == chosen)["constraints"].get("required_places") or []
    weights = sorted(profile["weights"].items(), key=lambda kv: -kv[1])
    st.markdown(
        chip(f"동적 키워드: {', '.join(kw) if kw else '없음'}", "on")
        + "".join(chip(f"필수: {emoji(r['keyword'])} {r['keyword']} ≤ {r['max_m']}m", "on") for r in required)
        + chip(f"소음 민감: {'예 (정숙성 ≥' + str(profile['min_quietness']) + ')' if profile['noise_sensitive'] else '아니오'}")
        + "".join(chip(f"{AXIS_LABEL[k]} {v:.2f}") for k, v in weights if v > 0)
        + chip(f"파싱: {profile['parse_method']}"),
        unsafe_allow_html=True,
    )

    st.markdown("#### Top 3 추천 생활권")
    cols = st.columns(len(recs) or 1)
    for col, r in zip(cols, recs):
        col.markdown(search_card(r, kw), unsafe_allow_html=True)

    st.markdown("#### Trade-off 리포트")
    method = "LLM 작성 · 수치 가드레일 통과" if report["narrative_method"] == "llm" else "결정론적 템플릿"
    st.markdown(f'<div class="sf-report">{html.escape(report["narrative"])}</div>', unsafe_allow_html=True)
    st.caption(f"{method} · 모든 숫자는 Python 계산 결과 · {meta['elapsed_sec']}초 · API {meta.get('api_sources', {})}")

    tabs = st.tabs(["지도", "실질 월 주거비", "상권 레이더", "전체 구역 표", "Loop B 트랙", "실행 기록"])
    with tabs[0]:
        ss.sr_layers = [k for k in ss.sr_layers if k in kw]
        c1, c2 = st.columns([2, 1])
        c1.multiselect("지도에 표시할 장소", kw, key="sr_layers", format_func=lambda k: f"{emoji(k)} {k}")
        c2.checkbox("소음시설 위치 보기", key="sr_noise")
        ring = max([r["max_m"] for r in required], default=RADIUS_M["dynamic"])
        st.plotly_chart(
            zone_map(evals, recs, final["school"], ss.sr_layers, ss.sr_noise, ring),
            width="stretch",
            config={"scrollZoom": True, "displayModeBar": False},
        )
        st.caption(f"Top 3 주변 원 = 반경 {ring}m · 보라 점 = 선택한 장소(카카오 로컬 실제 좌표) · 빨간 점 = 150m 내 소음시설")
    with tabs[1]:
        relaxed = next((tr["constraints"]["max_budget_krw"] for tr in rs["tracks"] if tr["id"] == chosen), None)
        st.plotly_chart(
            cost_bars(evals, recs, profile["max_budget_converted_krw"], relaxed),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption("막대 = 환산월세 중앙값(진한 색) + 월 통학 교통비(옅은 색). 막대 끝 숫자 = 실질 월 주거비.")
    with tabs[2]:
        if recs:
            st.plotly_chart(radar(recs), width="stretch", config={"displayModeBar": False})
    with tabs[3]:
        st.dataframe(zones_table(final), width="stretch", hide_index=True)
    with tabs[4]:
        st.dataframe(tracks_table(final), width="stretch", hide_index=True)
    with tabs[5]:
        st.download_button(
            "실행 트레이스 JSON 다운로드",
            json.dumps(final, ensure_ascii=False, indent=1, default=str),
            file_name="spotfit_trace.json",
            mime="application/json",
        )
        st.json(final["execution_trace"], expanded=False)


BROWSE_INTRO = """
#### 어디부터 봐야 할지 모르겠다면, 먼저 둘러보세요
학교만 고르고 **주변 생활권 둘러보기**를 누르면 에이전트들이 주변 상권을 전부 조사합니다.

- 상권마다 **실거래 시세 · 학교까지 통학 시간과 교통비 · 소음 · 편의시설**을 보여주고 💰가성비형 · 🚶통학 최강형 · 🌙조용한 주거형 · 🍜상권 풍부형으로 분류합니다
- '헬스장 도보 5분 이내 필수'처럼 적으면 그 장소들의 **실제 위치를 지도에** 띄우고 상권별 충족 여부를 표시합니다
- 마음에 드는 곳을 **♥ 찜**하면 공통점에서 예산·통학·정숙성을 추론해 **② 조건 걸기**의 첫 조건으로 넣어 드립니다

조건을 이미 알고 있다면 왼쪽 아래 버튼으로 **②** 단계로 바로 건너뛸 수 있어요.
"""


def cond_icon(c: dict) -> str:
    return emoji(c["keyword"]) if c["type"] == "place" else CONDITION_ICON[c["type"]]


def short(name: str) -> str:
    return name.split("·")[0]


def quick_conditions(metrics: dict, ex: dict, conds: list[dict]) -> list[tuple[dict, str]]:
    """One-click conditions for the slots that are still empty, from the local market."""
    taken = {(c["type"], c.get("keyword")) for c in conds}
    out = []
    if ("budget", None) not in taken and ex.get("budget_ref"):
        value = int(round(ex["budget_ref"] / 10_000) * 10_000)
        out.append(({"type": "budget", "value": value}, f"💰 예산 {fmt_man(value)} (시세 중앙값)"))
    if ("commute", None) not in taken:
        times = sorted(m["commute_min"] for m in metrics.values())
        value = max(10, int(round(times[len(times) // 2] / 5) * 5))
        out.append(({"type": "commute", "value": value}, f"🚌 통학 {value}분 이내"))
    if ("quiet", None) not in taken:
        out.append(({"type": "quiet", "value": filters.QUIET_DEFAULT}, "🌙 밤에 조용한 곳"))
    for kw in ex["keywords"]:
        if ("place", kw) not in taken:
            out.append(({"type": "place", "keyword": kw, "max_m": 5 * WALK_M_PER_MIN}, f"{emoji(kw)} {kw} 5분"))
    return [({**c, "source": "제안"}, text) for c, text in out]


def filter_events(metrics: dict, conds: list[dict], out: dict, sug: dict | None, fetched: list[str]) -> list[dict]:
    """Right-column log for step ②: the same deterministic checks the Scorer runs, and the
    critic's relaxation analysis (Loop B) when too few zones are left."""
    ev = [{"agent": "Profiler", "level": "info", "msg": f"둘러보기에서 조사한 상권 {len(metrics)}곳에서 시작 (실거래·통학·소음·상권은 계산 완료)"}]
    if fetched:
        ev.append({"agent": "Commercial", "level": "tool", "msg": f"새 장소 조건 {fetched} → 상권 {len(metrics)}곳 카카오 반경 검색"})
    for step in out["steps"]:
        c = step["condition"]
        names = ", ".join(short(metrics[z]["name"]) for z in step["removed"]) or "없음"
        ev.append({
            "agent": "Scorer",
            "level": "result",
            "msg": f"{filters.label(c)} ({c.get('source', '입력')}) → 걸리는 곳 {len(step['failed'])}곳, 새로 탈락 {len(step['removed'])}곳({names}) · 남은 {step['left']}곳",
        })
    if sug:
        ev.append({"agent": "Critic", "level": "warn", "msg": f"남은 상권 {sug['left']}곳 < {MIN_PASSED_ZONES}곳 — 탈락 사유 진단: {sug['diagnosis']}"})
        if sug["options"]:
            tried = " / ".join(f"{o['label']} → {len(o['remaining'])}곳" for o in sug["options"][:4])
            ev.append({"agent": "Critic", "level": "reflect", "msg": f"[Loop B] Reflection #1: 완화안 비교 — {tried}"})
            best = sug["options"][0]
            names = ", ".join(short(metrics[z]["name"]) for z in best["remaining"][:4])
            ev.append({"agent": "Critic", "level": "decision", "msg": f"추천: {best['label']} → {len(best['remaining'])}곳({names})"})
        else:
            ev.append({"agent": "Critic", "level": "warn", "msg": "완화해도 늘어나는 상권이 없음 — 조건을 빼야 함"})
    return ev


def render_filter(res: dict) -> None:
    metrics, ex, school = res["zone_evaluations"], res["explore"], res["school"]
    synthetic_banner(res["run_meta"])
    conds = ss.conds
    apply_data_settings()
    fetched = filters.ensure_places(metrics, conds)
    out = filters.apply(metrics, conds)
    po = ss.get("pref_override")
    weights = po["weights"] if po else BASE_WEIGHTS
    ranked = sorted(out["remaining"], key=lambda z: -composite(metrics[z]["scores"], weights))
    liked = {z for z in metrics if ss.get(f"like_{z}")}
    total = len(metrics)

    st.markdown(f"#### {school['name']} 주변 상권 · 남은 {len(ranked)}/{total}곳")
    funnel = [chip(f"전체 {total}곳")] + [
        chip(f"{cond_icon(s['condition'])} {filters.label(s['condition'])} → {s['left']}곳", "on") for s in out["steps"]
    ]
    st.markdown('<span class="sf-arrow">→</span>'.join(funnel), unsafe_allow_html=True)
    lost = [metrics[z]["name"] for z in liked if z in out["reasons"]]
    if lost:
        st.caption(f"♥ 찜한 {', '.join(lost)}이(가) 조건에 걸려 빠졌어요. 아래 '빠진 상권'에서 사유를 볼 수 있어요.")

    with st.form("cond_form", clear_on_submit=True, border=False):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        c1.text_input(
            "조건 추가",
            key="cond_input",
            placeholder="예: 예산 50만 · 통학 20분 · 헬스장 도보 5분 · 밤에 조용한 곳",
            help="예산(만 원), 통학(분), 정숙성(조용한 곳), 장소(헬스장·스터디카페·코인빨래방·공원·도서관 ...). 같은 종류를 다시 쓰면 값이 바뀝니다.",
        )
        c2.form_submit_button("추가", on_click=add_typed_condition, width="stretch")
    msg = ss.pop("cond_msg", None)
    if msg:
        (st.caption if msg[0] == "ok" else st.warning)(("✓ " if msg[0] == "ok" else "") + msg[1])
    quick = quick_conditions(metrics, ex, conds)
    if quick:
        st.caption(f"빠른 추가 · 장소는 도보 5분({5 * WALK_M_PER_MIN}m) 이내, 조용한 곳은 정숙성 {filters.QUIET_DEFAULT}점 이상")
        cols = st.columns(min(3, len(quick)))
        for i, (c, text) in enumerate(quick[:8]):
            cols[i % len(cols)].button(text, key=f"quick_{i}", on_click=add_condition, args=(c,), width="stretch")

    if conds:
        with st.container(border=True):
            for i, step in enumerate(out["steps"]):
                c = step["condition"]
                a, b, x = st.columns([5, 4, 1], vertical_alignment="center")
                a.markdown(
                    f"{cond_icon(c)} **{html.escape(filters.label(c))}** {chip(c.get('source', '입력'))}",
                    unsafe_allow_html=True,
                )
                names = ", ".join(short(metrics[z]["name"]) for z in step["failed"])
                b.markdown(
                    f'<div class="sf-pc">걸리는 곳 {len(step["failed"])}곳' + (f": {html.escape(names)}" if names else "") + "</div>",
                    unsafe_allow_html=True,
                )
                x.button("✕", key=f"rm_{i}", on_click=remove_condition, args=(i,), help="이 조건 빼기")
    else:
        st.info("아직 건 조건이 없어요. 위에 입력하거나 제안 버튼으로 하나씩 걸어 보세요.", icon="➕")

    sug = filters.suggest(metrics, conds)
    if sug:
        with st.container(border=True):
            head = "조건을 모두 만족하는 상권이 없어요." if sug["left"] == 0 else f"조건을 모두 만족하는 상권이 {sug['left']}곳뿐이에요."
            st.markdown(f"**🔁 Critic · Loop B** — {head} 탈락 사유: {sug['diagnosis']}")
            for j, o in enumerate(sug["options"][:4]):
                a, b = st.columns([7, 2], vertical_alignment="center")
                names = ", ".join(short(metrics[z]["name"]) for z in o["remaining"][:4])
                a.markdown(f"{'⭐ ' if j == 0 else ''}**{html.escape(o['label'])}** → {len(o['remaining'])}곳 ({html.escape(names)})")
                b.button("적용", key=f"relax_{j}", on_click=use_conditions, args=(o["conditions"], o["label"]), width="stretch")
            if not sug["options"]:
                st.caption("어떤 조건을 완화하거나 빼도 늘어나는 상권이 없어요.")

    st.button(
        f"🔎 남은 {len(ranked)}곳으로 Top 3 리포트 받기 (에이전트 검색)",
        type="primary",
        on_click=request_search,
        key="filter_search",
    )
    st.caption(
        "이 조건으로 Planner → 병렬 조사 → Scorer → Critic → Synthesizer가 다시 계산해 Top 3와 트레이드오프 리포트를 씁니다. "
        f"남은 곳이 {MIN_PASSED_ZONES}곳 미만이면 Critic이 Loop B로 완화 트랙을 비교합니다."
    )

    place_kw = [c["keyword"] for c in conds if c["type"] == "place"]
    excluded = {z: " · ".join(r["text"] for r in rs) for z, rs in out["reasons"].items()}
    st.plotly_chart(
        explore_map(metrics, school, ss.ex_dim, liked, place_kw or ss.ex_layers, False, None, excluded),
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": False},
        key="filter_map",
    )
    st.caption(
        f"회색 ✗ = 조건으로 빠진 상권 · 색 원 = 남은 상권(진할수록 {DIM_LABEL[ss.ex_dim]} 좋음) · "
        "보라 점 = 조건에 건 장소의 실제 위치(카카오 로컬)"
    )

    required = [c for c in conds if c["type"] == "place"]
    card_kw = list(dict.fromkeys(place_kw + ex["keywords"]))[:4]
    st.markdown(f"##### 남은 상권 {len(ranked)}곳 · 종합 점수 순" + (" (찜 기반 가중치)" if po else ""))
    cols = st.columns(3)
    for i, z in enumerate(ranked):
        m = metrics[z]
        with cols[i % 3]:
            with st.container(border=True):
                score = composite(m["scores"], weights)
                st.markdown(
                    f'<div class="sf-rank">{i + 1}위 · 종합 {score:.1f}점{" · ♥ 찜" if z in liked else ""}</div>'
                    + browse_card(m, card_kw, required),
                    unsafe_allow_html=True,
                )
    if out["reasons"]:
        with st.expander(f"빠진 상권 {len(out['reasons'])}곳과 사유", expanded=not ranked):
            gone = sorted(out["reasons"].items(), key=lambda kv: len(kv[1]))
            rows = "".join(
                f"<div class='sf-pc'><s>{html.escape(metrics[z]['name'])}</s>{' ♥' if z in liked else ''} — "
                + html.escape(" · ".join(r["text"] for r in rs))
                + "</div>"
                for z, rs in gone
            )
            st.markdown(rows, unsafe_allow_html=True)

    render_trace(filter_events(metrics, conds, out, sug, fetched), STAGES[SEARCH])


with left:
    if mode == BROWSE:
        if ss.get("explore_result"):
            render_browse(ss.explore_result)
        elif not go_explore:
            st.markdown(BROWSE_INTRO)
    elif ss.sr_view == "result" and ss.get("result"):
        st.button("← ② 조건 다시 걸기", on_click=show_conditions)
        render_search(ss.result)
    elif ss.get("explore_result"):
        if not go_search:
            render_filter(ss.explore_result)
    elif not go_explore:
        st.warning("주변 상권 조사에 실패했어요. 학교 이름을 확인한 뒤 ①에서 다시 둘러보기를 눌러 주세요.", icon="⚠️")
