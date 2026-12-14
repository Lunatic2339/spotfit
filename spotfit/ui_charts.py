"""Plotly figures for the dashboard.

Color follows the entity: Top 1/2/3 keep categorical slots 1-3 (validated
all-pairs, light surface) on the map, the cost bars and the radar; every other
zone is neutral gray. Sub-3:1 slots are relieved by direct labels + table view.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go

from .scoring import AXES, AXIS_LABEL

RANK_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
RANK_TINT = {1: "#9dc8f7", 2: "#f9b896", 3: "#86dcc9"}
OTHER, OTHER_TINT = "#a3a3a3", "#d6d6d6"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# Places layer: one color for "places you asked for" (type shown by the emoji label),
# status-critical red for noise venues (negative meaning, labeled in hover + legend).
PLACE_COLOR, NOISE_COLOR = "#6a4ce2", "#dc3c3d"
PLACE_EMOJI = {"헬스장": "🏋️", "스터디카페": "📚", "코인빨래방": "🧺", "빨래방": "🧺", "공원": "🌳", "도서관": "📖", "필라테스": "🧘", "수영장": "🏊"}
# Sequential (magnitude) ramp for the browse map: one hue, darker = better score
SEQ_SCALE = [[0.0, "#84b9f3"], [0.5, "#2370cd"], [1.0, "#0e3d7e"]]


def emoji(keyword: str) -> str:
    return PLACE_EMOJI.get(keyword, "📍")


def _ring(lat: float, lng: float, radius_m: float, n: int = 60) -> tuple[list, list]:
    lats, lngs = [], []
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        lats.append(lat + radius_m * math.cos(a) / 111_000)
        lngs.append(lng + radius_m * math.sin(a) / (111_000 * math.cos(math.radians(lat))))
    return lats, lngs


def place_traces(zones: list[dict], keywords: list[str], show_noise: bool) -> list[go.Scattermap]:
    traces = []
    for kw in keywords:
        seen, lat, lng, hover = set(), [], [], []
        for m in zones:
            for p in (m.get("places", {}).get(kw) or {}).get("places", []):
                if p["id"] in seen:
                    continue
                seen.add(p["id"])
                lat.append(p["lat"])
                lng.append(p["lng"])
                hover.append(f"{emoji(kw)} <b>{p['name']}</b><br>{m['name']}에서 {p['distance_m']}m")
        if lat:
            traces.append(
                go.Scattermap(
                    lat=lat, lon=lng, mode="markers+text", name=f"{emoji(kw)} {kw}",
                    marker=dict(size=9, color=PLACE_COLOR, opacity=0.85),
                    text=[emoji(kw)] * len(lat), textposition="top center", textfont=dict(size=13),
                    hovertemplate="%{customdata}<extra></extra>", customdata=hover,
                )
            )
    if show_noise:
        seen, lat, lng, hover = set(), [], [], []
        for m in zones:
            for p in m.get("noise_places", []):
                if p["id"] in seen:
                    continue
                seen.add(p["id"])
                lat.append(p["lat"])
                lng.append(p["lng"])
                hover.append(f"<b>{p['name']}</b> ({p.get('keyword', '')})<br>{m['name']} 150m 이내")
        if lat:
            traces.append(
                go.Scattermap(
                    lat=lat, lon=lng, mode="markers", name="소음시설 (술집·노래방·PC방·모텔)",
                    marker=dict(size=7, color=NOISE_COLOR, opacity=0.8),
                    hovertemplate="%{customdata}<extra></extra>", customdata=hover,
                )
            )
    return traces


def _fit(fig: go.Figure, points: list[tuple[float, float]], height: int) -> go.Figure:
    lats, lngs = [p[0] for p in points], [p[1] for p in points]
    span_lng = max(0.01, max(lngs) - min(lngs))
    span_lat = max(0.01, max(lats) - min(lats)) / math.cos(math.radians(sum(lats) / len(lats)))
    # MapLibre tiles are 512 px: at zoom z one pixel spans 360 / (512 * 2^z) degrees
    zoom = min(math.log2(540 * 360 / (span_lng * 512)), math.log2((height - 60) * 360 / (span_lat * 512))) - 0.55
    fig.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=(min(lats) + max(lats)) / 2, lon=(min(lngs) + max(lngs)) / 2),
            zoom=round(min(zoom, 15.5), 2),
        ),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(255,255,255,0.85)"),
    )
    return _layout(fig, height, showlegend=True)


def _school_trace(school: dict) -> go.Scattermap:
    return go.Scattermap(
        lat=[school["lat"]], lon=[school["lng"]], mode="markers+text", marker=dict(size=14, color=INK),
        text=[school["name"]], textposition="bottom center", textfont=dict(size=12, color=INK),
        name="학교", hoverinfo="text",
    )
FONT = dict(family='system-ui, -apple-system, "Segoe UI", "Malgun Gothic", sans-serif', color=INK, size=13)


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=FONT,
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12), bordercolor=AXIS),
        **kw,
    )
    return fig


def rank_of(zone_id: str, recs: list[dict]) -> int | None:
    for r in recs:
        if r["zone_id"] == zone_id:
            return r["rank"]
    return None


def zone_map(
    evals: dict,
    recs: list[dict],
    school: dict,
    keywords: list[str] | None = None,
    show_noise: bool = False,
    ring_m: int | None = None,
) -> go.Figure:
    others = [m for m in evals.values() if rank_of(m["zone_id"], recs) is None]
    fig = go.Figure()
    if ring_m:
        for r in recs:
            lats, lngs = _ring(r["lat"], r["lng"], ring_m)
            fig.add_trace(
                go.Scattermap(
                    lat=lats, lon=lngs, mode="lines", line=dict(color=RANK_COLOR[r["rank"]], width=1.5),
                    hoverinfo="skip", showlegend=False,
                )
            )
    for trace in place_traces(recs, keywords or [], show_noise):
        fig.add_trace(trace)
    if others:
        fig.add_trace(
            go.Scattermap(
                lat=[m["lat"] for m in others],
                lon=[m["lng"] for m in others],
                mode="markers+text",
                marker=dict(size=11, color=OTHER),
                text=[m["name"].split("·")[0] for m in others],
                textposition="bottom center",
                textfont=dict(size=11, color=INK2),
                name="평가했지만 탈락",
                hovertemplate="%{customdata}<extra></extra>",
                customdata=[_hover(m) for m in others],
            )
        )
    for r in recs:
        fig.add_trace(
            go.Scattermap(
                lat=[r["lat"]],
                lon=[r["lng"]],
                mode="markers+text",
                marker=dict(size=20, color=RANK_COLOR[r["rank"]]),
                text=[f"{r['rank']}위 {r['name']}"],
                textposition="bottom center" if r["rank"] == 2 else "top center",
                textfont=dict(size=13, color=INK),
                name=f"{r['rank']}위 {r['name']}",
                hovertemplate="%{customdata}<extra></extra>",
                customdata=[_hover(r)],
            )
        )
    fig.add_trace(_school_trace(school))
    points = [(m["lat"], m["lng"]) for m in evals.values()] + [(school["lat"], school["lng"])]
    return _fit(fig, points, 480)


DIM_VALUE = {
    "cost": lambda m: f"{m['effective_cost'] / 10_000:.0f}만" if m["effective_cost"] is not None else "-",
    "commute": lambda m: f"{m['commute_min']}분",
    "quietness": lambda m: f"소음 {sum(m['noise_counts'].values())}곳",
    "amenity": lambda m: f"상권 {(m['scores']['convenience'] + m['scores']['food_study']) / 2:.0f}",
}


def explore_map(
    metrics: dict,
    school: dict,
    dim: str,
    liked: set[str],
    keywords: list[str],
    show_noise: bool,
    focus: list[str] | None = None,
    excluded: dict[str, str] | None = None,
) -> go.Figure:
    """Browse map: every zone, colored by one dimension's 0-100 score (darker = better).
    excluded: zone id -> why it was ruled out (step ②); those are drawn grey."""
    from .explore import dim_scores

    excluded = excluded or {}
    out = [m for m in metrics.values() if m["zone_id"] in excluded]
    zones = [m for m in metrics.values() if m["zone_id"] not in excluded]
    shown = [m for m in zones if not focus or m["zone_id"] in focus]
    fig = go.Figure()
    for m in shown:
        lats, lngs = _ring(m["lat"], m["lng"], 500)
        fig.add_trace(go.Scattermap(lat=lats, lon=lngs, mode="lines", line=dict(color=AXIS, width=1), hoverinfo="skip", showlegend=False))
    for trace in place_traces(shown, keywords, show_noise):
        fig.add_trace(trace)
    if out:
        fig.add_trace(
            go.Scattermap(
                lat=[m["lat"] for m in out],
                lon=[m["lng"] for m in out],
                mode="markers+text",
                marker=dict(size=13, color=OTHER, opacity=0.7),
                text=[f"✗ {m['name'].split('·')[0]}" for m in out],
                textposition="top center",
                textfont=dict(size=11, color=INK2),
                name="탈락",
                hovertemplate="%{customdata}<extra></extra>",
                customdata=[f"<b>{m['name']}</b><br>탈락: {excluded[m['zone_id']]}" for m in out],
            )
        )
    scores = [dim_scores(m)[dim] for m in zones]
    fig.add_trace(
        go.Scattermap(
            lat=[m["lat"] for m in zones],
            lon=[m["lng"] for m in zones],
            mode="markers+text",
            marker=dict(
                size=19, color=scores, colorscale=SEQ_SCALE, cmin=0, cmax=100, showscale=True,
                colorbar=dict(title=dict(text="점수<br>(진할수록<br>좋음)", font=dict(size=11)), thickness=10, len=0.55, x=1.0),
            ),
            text=[("♥ " if m["zone_id"] in liked else "") + f"{m['name'].split('·')[0]} {DIM_VALUE[dim](m)}" for m in zones],
            textposition="top center",
            textfont=dict(size=12, color=INK),
            name="생활권",
            hovertemplate="%{customdata}<extra></extra>",
            customdata=[
                f"<b>{m['name']}</b> · {m['archetype']['emoji']} {m['archetype']['label']}<br>"
                + (f"실질 월 주거비 {m['effective_cost'] / 10_000:.1f}만 원<br>" if m["effective_cost"] is not None else "")
                + f"편도 {m['commute_min']}분 · 150m 소음시설 {sum(m['noise_counts'].values())}곳"
                for m in zones
            ],
        )
    )
    fig.add_trace(_school_trace(school))
    points = [(m["lat"], m["lng"]) for m in (shown if focus else metrics.values())] + [(school["lat"], school["lng"])]
    return _fit(fig, points, 520)


def _hover(m: dict) -> str:
    return (
        f"<b>{m['name']}</b><br>실질 월 주거비 {m['effective_cost'] / 10_000:.1f}만 원"
        f"<br>편도 {m['commute_min']}분 · 정숙성 {m['scores']['quietness']:.0f} · 종합 {m['composite']:.1f}점"
        if m.get("effective_cost") is not None
        else f"<b>{m['name']}</b><br>시세 표본 없음"
    )


def cost_bars(evals: dict, recs: list[dict], budget_krw: int, relaxed_budget_krw: int | None) -> go.Figure:
    rows = [m for m in evals.values() if m.get("effective_cost") is not None]
    rows.sort(key=lambda m: m["effective_cost"], reverse=True)  # cheapest at the top
    names = [m["name"] for m in rows]
    ranks = [rank_of(m["zone_id"], recs) for m in rows]
    rent = [m["rent_median"] / 10_000 for m in rows]
    commute = [m["commute_cost"]["cost_krw"] / 10_000 for m in rows]
    total = [m["effective_cost"] / 10_000 for m in rows]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=names,
            x=rent,
            orientation="h",
            name="환산월세 중앙값",
            marker=dict(color=[RANK_COLOR.get(r, OTHER) for r in ranks], line=dict(color=SURFACE, width=2)),
            hovertemplate="%{y}<br>환산월세 중앙값 %{x:.1f}만 원<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=names,
            x=commute,
            orientation="h",
            name="월 통학 교통비",
            marker=dict(color=[RANK_TINT.get(r, OTHER_TINT) for r in ranks], line=dict(color=SURFACE, width=2)),
            text=[f"{t:.1f}만" for t in total],
            textposition="outside",
            textfont=dict(color=INK, size=12),
            cliponaxis=False,
            hovertemplate="%{y}<br>월 교통비 %{x:.1f}만 원<extra></extra>",
        )
    )
    relaxed = relaxed_budget_krw and relaxed_budget_krw != budget_krw
    fig.add_vline(x=budget_krw / 10_000, line=dict(color=INK2, width=1.5, dash="dash"))
    fig.add_annotation(
        x=budget_krw / 10_000, y=1.0, yref="paper", text=f"원래 예산 {budget_krw / 10_000:.0f}만 ",
        showarrow=False, yanchor="bottom", xanchor="right" if relaxed else "center", font=dict(size=11, color=INK2),
    )
    if relaxed:
        fig.add_vline(x=relaxed_budget_krw / 10_000, line=dict(color=INK2, width=1, dash="dot"))
        fig.add_annotation(
            x=relaxed_budget_krw / 10_000, y=1.0, yref="paper", text=f" 완화 예산 {relaxed_budget_krw / 10_000:.0f}만",
            showarrow=False, yanchor="bottom", xanchor="left", font=dict(size=11, color=INK2),
        )
    fig.update_xaxes(title="만 원 / 월 (예산선은 환산월세 기준)", gridcolor=GRID, zeroline=False, linecolor=AXIS, range=[0, max(total) * 1.15])
    fig.update_yaxes(linecolor=AXIS, ticks="")
    # Colors encode the zone (Top 1-3), lightness encodes the segment: the caption
    # under the chart explains it, a legend swatch would show only one zone's color.
    return _layout(fig, max(300, 46 * len(rows) + 70), barmode="stack", bargap=0.35, showlegend=False)


def living_cost_bars(evals: dict, min_samples: int) -> go.Figure:
    """Step ①: 환산월세 중앙값 + 월 통학 교통비 per zone, cheapest at the top. One hue for
    rent and its tint for the commute fare (the same two segments in every row, so a
    legend reads them); a zone with too few deals is labelled, not hidden."""
    rows = [m for m in evals.values() if m.get("effective_cost") is not None]
    rows.sort(key=lambda m: m["effective_cost"], reverse=True)
    weak = [m["rent"].get("n", 0) < min_samples for m in rows]
    names = [m["name"] + (" ⚠" if w else "") for m, w in zip(rows, weak)]
    rent = [m["rent_median"] / 10_000 for m in rows]
    commute = [m["commute_cost"]["cost_krw"] / 10_000 for m in rows]
    total = [m["effective_cost"] / 10_000 for m in rows]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=names, x=rent, orientation="h", name="환산월세 중앙값",
            marker=dict(color=RANK_COLOR[1], line=dict(color=SURFACE, width=2)),
            hovertemplate="%{y}<br>환산월세 중앙값 %{x:.1f}만 원<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=names, x=commute, orientation="h", name="월 통학 교통비",
            marker=dict(color=RANK_TINT[1], line=dict(color=SURFACE, width=2)),
            text=[f"{t:.1f}만" + ("?" if w else "") for t, w in zip(total, weak)],
            textposition="outside", textfont=dict(color=INK, size=12), cliponaxis=False,
            hovertemplate="%{y}<br>월 교통비 %{x:.1f}만 원<extra></extra>",
        )
    )
    fig.update_xaxes(title="만 원 / 월", gridcolor=GRID, zeroline=False, linecolor=AXIS, range=[0, max(total, default=1) * 1.15])
    fig.update_yaxes(linecolor=AXIS, ticks="")
    return _layout(
        fig, max(300, 40 * len(rows) + 90), barmode="stack", bargap=0.35, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
    )


def radar(recs: list[dict]) -> go.Figure:
    axes = [a for a in AXES if all(r["scores"].get(a) is not None for r in recs)]
    labels = [AXIS_LABEL[a] for a in axes]
    fig = go.Figure()
    for r in recs:
        values = [r["scores"][a] for a in axes]
        color = RANK_COLOR[r["rank"]]
        rgb = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(
            go.Scatterpolar(
                r=values + values[:1],
                theta=labels + labels[:1],
                name=f"{r['rank']}위 {r['name']}",
                line=dict(color=color, width=2),
                fill="toself",
                fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.08)",
                marker=dict(size=8, color=color, line=dict(color=SURFACE, width=2)),
                hovertemplate="%{theta}: %{r:.0f}점<extra>" + r["name"] + "</extra>",
            )
        )
    fig.update_layout(
        polar=dict(
            bgcolor=SURFACE,
            radialaxis=dict(range=[0, 100], gridcolor=GRID, linecolor=AXIS, tickfont=dict(size=10, color=INK2), angle=90),
            angularaxis=dict(gridcolor=GRID, linecolor=AXIS, tickfont=dict(size=13)),
        ),
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
    )
    return _layout(fig, 440)
