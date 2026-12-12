"""SpotFit AI dashboard (Streamlit).

    uv run streamlit run app.py

Two entry points:
    🗺️ 둘러보기       no conditions: every zone around the school, archetypes, places on the
                      map; like a few zones -> inferred preferences -> one-click agent search
    🔎 조건으로 찾기   conditions first: Planner -> workers -> Scorer -> Critic (Loop B) -> Top 3
Right column: live agent trace for the current mode.
"""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from spotfit import trace, zones
from spotfit.chat import ChatContext, chat_turn
from spotfit.config import MIN_RELIABLE_SAMPLES, RADIUS_M, settings
from spotfit.explore import DIM_LABEL, DIMS, dim_scores, infer_preferences
from spotfit.runner import DEMO_REQUEST, run, run_explore
from spotfit.scoring import AXIS_LABEL, fmt_man
from spotfit.ui_charts import RANK_COLOR, chat_map, cost_bars, emoji, explore_map, radar, zone_map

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
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BROWSE, SEARCH, CHAT = "🗺️ 둘러보기", "🔎 조건으로 찾기", "💬 대화"
DATA_MODES = ["auto", "offline", "refresh", "mock"]
STAGES = {
    BROWSE: ["Planner", "Workers", "Profiler"],
    SEARCH: ["Planner", "Workers", "Scorer", "Critic", "Synthesizer"],
    CHAT: ["Chat", "Tool", "Verifier"],
}
EVENTS_KEY = {BROWSE: "events_browse", SEARCH: "events_search", CHAT: "events_chat"}
WORKER_AGENTS = {"Market", "Commute", "Commercial"}
SOURCE_LABEL = {"live": "실시간 API", "cache": "API 캐시", "synthetic": "SYNTHETIC", "computed": "계산"}
RELAXED_DEMO = {
    **DEMO_REQUEST,
    "max_budget_krw": 600_000,
    "max_commute_min": 25,
    "lifestyle_text": "공원 산책 좋아하고 코인빨래방 가까우면 좋겠어요. 술집 많은 번화가는 별로.",
}

ss = st.session_state

# ---------------------------------------------------------------------------
# Session defaults. Widgets that are hidden in the other mode would lose their
# value, so every persistent key is re-assigned at the top of each run.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "ui_mode": BROWSE,
    "in_school": DEMO_REQUEST["school_name"],
    "in_days": DEMO_REQUEST["commute_days_per_week"],
    "in_budget": DEMO_REQUEST["max_budget_krw"] // 10_000,
    "in_commute": DEMO_REQUEST["max_commute_min"],
    "in_text": DEMO_REQUEST["lifestyle_text"],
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


def set_search_inputs(req: dict) -> None:
    ss.update(
        in_school=req["school_name"],
        in_days=req["commute_days_per_week"],
        in_budget=int(req["max_budget_krw"] / 10_000),
        in_commute=req["max_commute_min"],
        in_text=req["lifestyle_text"],
        pref_override=None,
    )


def apply_preferences(pref: dict) -> None:
    """Like basket -> search conditions, then run the agent search right away."""
    ss.in_budget = int(min(200, max(20, pref["max_budget_krw"] // 10_000)))
    ss.in_commute = int(min(60, max(5, pref["max_commute_min"])))
    ss.in_days = pref["commute_days_per_week"]
    ss.in_text = ss.ex_text
    ss.pref_override = {
        "weights": pref["weights"],
        "min_quietness": pref["min_quietness"],
        "seed_zone_ids": pref["liked"],
        "note": pref["summary"],
        "names": pref["liked_names"],
    }
    ss.ui_mode = SEARCH
    ss.autorun = True
    ss.result = None


def clear_preferences() -> None:
    ss.pref_override = None


def chip(text: str, kind: str = "") -> str:
    return f'<span class="sf-chip {kind}">{html.escape(text)}</span>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def chat_examples() -> list[str]:
    pool = zones.find_pool(ss.in_school)
    names = [z["name"] for z in pool["zones"] if z.get("tier", 1) == 1] if pool else []
    a = names[1] if len(names) > 1 else "학교"
    b = names[0] if names else "학교"
    return [
        f"{a} 근처 500m 안에 헬스장 있어? 24시간 하는 곳이야?",
        f"{b}랑 {a} 차이가 뭐야?",
        "예산 45만 원, 통학 20분, 헬스장 도보 5분 이내 필수로 다시 찾아줘. 밤에 조용해야 해.",
        "학교 근처 코인빨래방 어디 있어?",
    ]


def queue_chat(text: str) -> None:
    ss.chat_pending = text


def reset_chat() -> None:
    for key in ("chat_ctx", "chat_history", "chat_display", "events_chat"):
        ss.pop(key, None)


with st.sidebar:
    st.radio("모드", [BROWSE, SEARCH, CHAT], key="ui_mode", horizontal=True, label_visibility="collapsed")
    mode = ss.ui_mode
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
    elif mode == CHAT:
        st.subheader("대화로 찾기")
        st.caption(
            "질문하면 에이전트가 카카오·국토부·계산 도구로 확인한 사실만 답합니다. "
            "답의 모든 숫자와 「이름」은 검증기가 도구 결과와 대조합니다."
        )
        st.text_input("학교", key="in_school", help=pool_help)
        st.slider("주당 등교 횟수", 1, 6, key="in_days")
        st.markdown("**예시 질문**")
        for i, q in enumerate(chat_examples()):
            st.button(q, key=f"chat_ex_{i}", on_click=queue_chat, args=(q,), width="stretch")
        st.button("대화 초기화", on_click=reset_chat, width="stretch")
    else:
        st.subheader("조건으로 찾기")
        st.text_input("학교", key="in_school", help=pool_help)
        st.slider("주당 등교 횟수", 1, 6, key="in_days")
        st.number_input("예산: 환산월세 상한 (만 원)", 20, 200, step=1, key="in_budget", help="환산월세 = 월세 + 보증금 × 4.5% ÷ 12")
        st.slider("최대 편도 통학 (분)", 5, 60, key="in_commute")
        st.text_area("생활 성향 (자유 입력)", key="in_text", height=110, help="'헬스장 필수', '도보 5분 안에 코인빨래방'처럼 쓰면 필수 장소 조건이 됩니다")
        if ss.get("pref_override"):
            po = ss.pref_override
            st.info(f"♥ 찜 기반 선호 적용 중: {', '.join(po['names'])}", icon="🗺️")
            st.button("찜 기반 선호 해제", on_click=clear_preferences, width="stretch")
        c1, c2 = st.columns(2)
        c1.button("데모: 불가능 조건", on_click=set_search_inputs, args=(DEMO_REQUEST,), width="stretch")
        c2.button("예시: 여유 조건", on_click=set_search_inputs, args=(RELAXED_DEMO,), width="stretch")
        go_search = st.button("🔎 최적 생활권 찾기", type="primary", width="stretch")
        if ss.pop("autorun", False):
            go_search = True

    with st.expander("실행 설정", expanded=False):
        st.radio(
            "데이터 모드", DATA_MODES, key="set_mode", horizontal=True,
            help="auto: 캐시→API / offline: 캐시만(발표용) / refresh: API 재호출 / mock: 전부 synthetic",
        )
        st.toggle("LLM 사용 (Planner·Synthesizer)", key="set_llm", disabled=not settings.openai_key)
        st.slider("Fake-Live 속도 (이벤트당 초)", 0.0, 0.8, step=0.05, key="set_delay")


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
    loop_b = sum("Reflection #" in e["msg"] for e in events)
    rewrites = sum("재작성 요청" in e["msg"] for e in events)
    if "Chat" not in stages or loop_a:
        pills.append(f'<span class="sf-stage {"done" if loop_a else ""}">Loop A ×{loop_a}</span>')
    if "Critic" in stages or loop_b:
        pills.append(f'<span class="sf-stage {"done" if loop_b else ""}">Loop B ×{loop_b}</span>')
    if "Chat" in stages:
        pills.append(f'<span class="sf-stage {"done" if rewrites else ""}">재작성 ×{rewrites}</span>')
    stage_ph.markdown(f'<div class="sf-stages">{"".join(pills)}</div>', unsafe_allow_html=True)


def apply_settings() -> None:
    settings.data_mode = ss.set_mode
    settings.use_llm = "auto" if ss.set_llm else "off"
    trace.set_delay(ss.set_delay)


def execute(kind: str, fn, request: dict) -> dict | None:
    apply_settings()
    events: list[dict] = []

    def on_event(ev: dict) -> None:
        events.append(ev)
        render_trace(events, STAGES[mode])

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
    res = execute("browse", run_explore, {"school_name": ss.in_school, "commute_days_per_week": ss.in_days, "lifestyle_text": ss.ex_text})
    ss.explore_result = res
    if res:
        ss.ex_layers = list(res["explore"]["keywords"][:2])
elif go_search:
    request = {
        "school_name": ss.in_school,
        "commute_days_per_week": ss.in_days,
        "max_budget_krw": int(ss.in_budget) * 10_000,
        "max_commute_min": ss.in_commute,
        "lifestyle_text": ss.in_text,
    }
    po = ss.get("pref_override")
    if po:
        request.update(
            weights_override=po["weights"],
            min_quietness_override=po["min_quietness"],
            seed_zone_ids=po["seed_zone_ids"],
            preference_note=po["note"],
        )
    res = execute("search", run, request)
    ss.result = res
    if res:
        required = [r["keyword"] for r in res["user_profile"].get("required_places", [])]
        ss.sr_layers = required or list(res["user_profile"]["dynamic_keywords"][:2])
elif mode != CHAT:
    render_trace(ss.get(EVENTS_KEY[mode], []), STAGES[mode])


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


def browse_card(m: dict, keywords: list[str]) -> str:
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
    status = {s["keyword"]: s for s in m.get("required_status", [])}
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
            st.button("이 선호로 에이전트 검색 →", type="primary", on_click=apply_preferences, args=(pref,))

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


# ---------------------------------------------------------------------------
# Chat mode
# ---------------------------------------------------------------------------
def md_safe(text: str) -> str:
    """Streamlit markdown reads ~x~ as strikethrough and $x$ as LaTeX."""
    return text.replace("~", "\\~").replace("$", "\\$")


def chat_context() -> ChatContext:
    pool = zones.find_pool(ss.in_school)
    school_name = pool["school"]["name"] if pool else ss.in_school

    def same(res):
        return bool(res) and res["user_profile"]["school_name"] == school_name and res["user_profile"]["commute_days_per_week"] == ss.in_days

    ctx = ss.get("chat_ctx")
    if ctx is None or ctx.school_name != ss.in_school or ctx.days != ss.in_days:
        ctx = ChatContext(
            ss.in_school,
            ss.in_days,
            search=ss.get("result") if same(ss.get("result")) else None,
            explore=ss.get("explore_result") if same(ss.get("explore_result")) else None,
        )
        ss.chat_ctx, ss.chat_history, ss.chat_display = ctx, [], []
    else:  # results produced in the other modes since
        if same(ss.get("result")):
            ctx.search = ss.result
        if same(ss.get("explore_result")):
            ctx.explore = ss.explore_result
    return ctx


def render_chat_item(item: dict) -> None:
    with st.chat_message(item["role"]):
        st.markdown(md_safe(item["content"]))
        if item["role"] != "assistant":
            return
        v = item.get("verification") or {}
        tools_used = item.get("tools") or []
        if v.get("fallback"):
            st.warning("검증 실패: 도구 결과로 확인되지 않은 내용이 있어 답을 보류했습니다.", icon="⚠️")
        elif v:
            st.caption(
                f"✅ 검증 통과 · 숫자 {v['numbers_checked']}개 · 「이름」 {v['names_checked']}개가 도구 결과와 일치 · 도구 {len(tools_used)}회"
                + (f" · 재작성 {v['rewrites']}회" if v.get("rewrites") else "")
            )
        if tools_used:
            with st.expander(f"근거 보기 · 도구 결과 {len(tools_used)}건"):
                for t in tools_used:
                    st.markdown(f"**{t['name']}** `{json.dumps(t['args'], ensure_ascii=False)}`")
                    st.code(t["output"][:5000], language="json")


def render_chat() -> None:
    render_trace(ss.get("events_chat", []), STAGES[CHAT])
    if not settings.openai_key:
        st.warning("대화 기능에는 OPENAI_API_KEY가 필요합니다.", icon="🔑")
        return
    if not ss.set_llm:
        st.info("실행 설정에서 'LLM 사용'을 켜면 대화할 수 있어요.", icon="💬")
        return
    ctx = chat_context()
    pool = zones.find_pool(ss.in_school)
    st.markdown(f"#### {pool['school']['name'] if pool else ss.in_school} 생활권 상담")
    if not ss.chat_display:
        st.markdown(
            "헬스장, 코인빨래방, 스터디카페처럼 **필요한 장소가 진짜 있는지**, 두 동네가 **무엇이 다른지**, "
            "**조건을 바꾸면 어디가 되는지** 물어보세요. 에이전트는 카카오 로컬·국토부 실거래·Python 계산 도구로 확인한 것만 답하고, "
            "카카오 데이터에 없는 정보(영업시간, 이용료, 리뷰)는 확인할 수 없다고 말합니다."
        )
    for item in ss.chat_display:
        render_chat_item(item)
    hits = ctx.place_hits
    if hits and ctx.latest():
        with st.expander(f"🗺️ 마지막으로 확인한 장소: {emoji(hits['keyword'])} {hits['keyword']} · 반경 {hits['radius']}m · {len(hits['places'])}곳", expanded=True):
            st.plotly_chart(chat_map(ctx.zones(), ctx.school(), hits), width="stretch", config={"scrollZoom": True, "displayModeBar": False})

    prompt = st.chat_input("예: 차골길 원룸촌 근처에 헬스장 있어?") or ss.pop("chat_pending", None)
    if not prompt:
        return
    with st.chat_message("user"):
        st.markdown(md_safe(prompt))
    apply_settings()
    events: list[dict] = []

    def on_event(ev: dict) -> None:
        events.append(ev)
        render_trace(events, STAGES[CHAT])

    out = None
    with st.chat_message("assistant"):
        with st.spinner("도구로 확인하고, 검증기가 답을 대조하는 중..."):
            try:
                out = chat_turn(ctx, ss.chat_history, prompt, on_event)
            except Exception as exc:
                st.error(f"대화 실패: {type(exc).__name__}: {exc}")
    trace.set_delay(0)
    ss.events_chat = events
    if out:
        ss.chat_history = out["messages"]
        ss.chat_display = [
            *ss.chat_display,
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": out["answer"], "verification": out["verification"], "tools": out["tools"]},
        ]
        if ctx.search:
            ss.result = ctx.search
        if ctx.explore:
            ss.explore_result = ctx.explore
        st.rerun()


BROWSE_INTRO = """
#### 어디부터 봐야 할지 모르겠다면, 먼저 둘러보세요
학교만 고르고 **주변 생활권 둘러보기**를 누르면 에이전트들이 주변 동네를 전부 조사합니다.

- 동네마다 **실거래 기반 실질 월 주거비 · 통학 시간 · 소음 · 상권**을 보여주고 💰가성비형 · 🚶통학 최강형 · 🌙조용한 주거형 · 🍜상권 풍부형으로 분류합니다
- '헬스장 도보 5분 이내 필수'처럼 적으면 그 장소들의 **실제 위치를 지도에** 띄우고 동네별 충족 여부를 표시합니다
- 마음에 드는 동네를 **♥ 찜**하면 공통점을 분석해 선호를 추론하고, 버튼 하나로 **조건 기반 에이전트 검색**으로 이어집니다
"""
SEARCH_INTRO = """
#### 내 예산·등교·성향으로 어느 동네에 살아야 할까?
왼쪽에 조건을 입력하고 **최적 생활권 찾기**를 누르세요.

1. **Planner** 자연어 성향 → 가중치 · 동적 상권 키워드 · 필수 장소 · 1차 후보 생활권
2. **Market · Commute · Commercial** 국토부 실거래가 · ODsay · 카카오 로컬을 구역별 병렬 호출 (Loop A: 표본 부족 시 기간 확장)
3. **Scorer** 환산월세 · 실질 월 주거비 · 6축 점수 · 하드 조건을 Python으로 계산
4. **Critic** 조건 충족 구역이 부족하면 탈락 원인을 진단하고 완화 트랙을 재탐색 (Loop B)
5. **Synthesizer** Top 3 · 트레이드오프 · 실제 매물 링크
"""

with left:
    if mode == CHAT:
        render_chat()
    elif mode == BROWSE:
        if ss.get("explore_result"):
            render_browse(ss.explore_result)
        elif not go_explore:
            st.markdown(BROWSE_INTRO)
    else:
        if ss.get("result"):
            render_search(ss.result)
        elif not go_search:
            st.markdown(SEARCH_INTRO)
