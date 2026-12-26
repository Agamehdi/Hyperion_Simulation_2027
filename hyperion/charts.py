"""Plotly chart kit for Hyperion v5 - one visual language for every figure."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---- design tokens -----------------------------------------------------------
BG = "rgba(0,0,0,0)"
GRID = "rgba(148,163,184,0.12)"
AXIS = "rgba(148,163,184,0.35)"
TEXT = "#E5E7EB"
MUTED = "#94A3B8"
ACCENT = "#22D3EE"
P90C, P50C, P10C = "#F87171", "#F8FAFC", "#A78BFA"   # v4 convention (red / dark / purple), dark-mode version
OIL, GAS, WATER, GINJ, CASH = "#34D399", "#FB7185", "#38BDF8", "#F59E0B", "#FBBF24"
SERIES = ["#22D3EE", "#34D399", "#A78BFA", "#F59E0B", "#FB7185", "#38BDF8", "#F472B6", "#A3E635", "#FCD34D", "#94A3B8"]
FONT = "Inter, Segoe UI, system-ui, sans-serif"
EDGE = "#0F172A"            # marker outline
HOVER_BG = "#0F172A"
DARK = True
PROFILE_CLASSIC = True      # Mehdi's realization + P-line style for production profiles
X_YEARS = True              # x axis in years from start (False = calendar dates)
REAL_COL = {"#34D399": "#00FF7F", "#059669": "#00FF7F", "#FB7185": "#FF5C8A", "#E11D48": "#FF5C8A",
            "#38BDF8": "#00BFFF", "#0284C7": "#00BFFF"}   # bright realization colours (Mehdi's matplotlib reference)


def set_theme(dark=False, classic=True, years=True):
    """Switch the chart palette (light is the default)."""
    global DARK, TEXT, MUTED, GRID, AXIS, P90C, P50C, P10C, OIL, GAS, WATER, GINJ, CASH, ACCENT, SERIES, EDGE, HOVER_BG
    global PROFILE_CLASSIC, X_YEARS
    DARK, PROFILE_CLASSIC, X_YEARS = bool(dark), bool(classic), bool(years)
    if dark:
        TEXT, MUTED, GRID, AXIS = "#E5E7EB", "#94A3B8", "rgba(148,163,184,0.12)", "rgba(148,163,184,0.35)"
        P90C, P50C, P10C = "#F87171", "#F8FAFC", "#C084FC"
        OIL, GAS, WATER, GINJ, CASH, ACCENT = "#34D399", "#FB7185", "#38BDF8", "#F59E0B", "#FBBF24", "#22D3EE"
        SERIES = ["#22D3EE", "#34D399", "#A78BFA", "#F59E0B", "#FB7185", "#38BDF8", "#F472B6", "#A3E635", "#FCD34D", "#94A3B8"]
        EDGE, HOVER_BG = "#0F172A", "#0F172A"
    else:
        TEXT, MUTED, GRID, AXIS = "#0F172A", "#64748B", "rgba(15,23,42,0.09)", "rgba(15,23,42,0.55)"
        P90C, P50C, P10C = "#FF0000", "#000000", "#800080"
        OIL, GAS, WATER, GINJ, CASH, ACCENT = "#059669", "#E11D48", "#0284C7", "#D97706", "#CA8A04", "#0891B2"
        SERIES = ["#0891B2", "#059669", "#7C3AED", "#D97706", "#E11D48", "#0284C7", "#DB2777", "#65A30D", "#CA8A04", "#475569"]
        EDGE, HOVER_BG = "#FFFFFF", "#FFFFFF"


def xvals(t, start):
    return np.asarray(t, dtype=float) if X_YEARS else to_dates(t, start)


def xtitle():
    return "Time (years)" if X_YEARS else None


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def style(fig, title=None, y=None, x=None, height=420, legend=True, subtitle=None):
    t = None
    if title:
        t = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(
        title=dict(text=t, x=0.0, xanchor="left", font=dict(size=16, color=TEXT)) if t else None,
        paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=10, r=10, t=(80 if subtitle else 60) if title else 20, b=10),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, bgcolor=BG, font=dict(size=11)),
        hoverlabel=dict(bgcolor=HOVER_BG, bordercolor=ACCENT, font=dict(family=FONT, color=TEXT)),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, title=x, title_font=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, title=y, title_font=dict(color=MUTED))
    return fig


def to_dates(t, start):
    return [start + timedelta(days=float(v) * 365.25) for v in t]


# ---- core: probabilistic fan chart -------------------------------------------
def classic_fan(t, data, start, color, title, unit, subtitle=None, height=420, annotate_end=False,
                annotate_peak=False, hline=None, quantity=None, max_real=400):
    """Profile chart in the style of Mehdi's reference: every realization in a light colour, solid P90 (red),
    P50 (black), P10 (purple), boxed peak values, framed axes, legend box top-right, x in years."""
    data = np.asarray(data, dtype=float)
    x = xvals(t, start)
    p90, p50, p10 = np.percentile(data, [10, 50, 90], axis=0)
    fig = go.Figure()
    idx = np.linspace(0, len(data) - 1, min(max_real, len(data))).astype(int)
    xs = list(x) + [None]
    rx, ry = [], []
    for k in idx:
        rx.extend(xs)
        ry.extend(list(data[k]) + [None])
    rc = REAL_COL.get(color.upper() if color.startswith("#") else color, None) or rgba(color, 0.35)
    q = quantity or (title.split("(")[0].strip())
    fig.add_trace(go.Scatter(x=rx, y=ry, mode="lines", line=dict(color=rc, width=0.9), opacity=0.5 if not DARK else 0.35,
                             name="All realizations", hoverinfo="skip", showlegend=False))
    u_ = f" ({unit})" if unit and not annotate_end else ""
    for arr, c, lab in ((p90, P90C, "P90"), (p50, P50C, "P50"), (p10, P10C, "P10")):
        fig.add_trace(go.Scatter(x=x, y=arr, mode="lines", line=dict(color=c, width=2.6), name=f"{lab} {q}{u_}",
                                 hovertemplate=f"{lab} %{{y:,.2f}}<extra></extra>"))
    box_bg = "rgba(255,255,255,0.92)" if not DARK else "rgba(15,23,42,0.92)"
    if annotate_peak:
        for k_, (arr, c, lab) in enumerate(((p90, P90C, "P90"), (p50, P50C, "P50"), (p10, P10C, "P10"))):
            j = int(np.argmax(arr))
            edge = j > 0.85 * (len(arr) - 1)
            fig.add_annotation(x=x[j], y=arr[j], text=f"{lab} Peak: {arr[j]:,.1f}", showarrow=False, yshift=14,
                               xanchor="right" if edge else "center", font=dict(color=c, size=11), bgcolor=box_bg,
                               bordercolor=c, borderwidth=1.2, borderpad=4)
    if annotate_end:
        for arr, c, lab in ((p90, P90C, "P90"), (p50, P50C, "P50"), (p10, P10C, "P10")):
            fig.add_annotation(x=x[-1], y=arr[-1], text=f"{arr[-1]:,.2f}", showarrow=False, xanchor="left", xshift=6,
                               font=dict(color=c, size=13), bgcolor=box_bg, bordercolor=c, borderwidth=1.4, borderpad=4)
    if hline is not None:
        val, lab, col = hline
        fig.add_hline(y=val, line=dict(color=col, dash="dash", width=1.4), annotation_text=lab,
                      annotation_font_color=col, annotation_position="top left")
    t_ = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    frame = "#334155" if not DARK else "rgba(148,163,184,0.55)"
    fig.update_layout(
        title=dict(text=t_, x=0.5, xanchor="center", font=dict(size=16, color=TEXT)),
        paper_bgcolor=BG, plot_bgcolor="#FFFFFF" if not DARK else "rgba(0,0,0,0)", height=height,
        font=dict(family=FONT, color=TEXT, size=12), margin=dict(l=10, r=14, t=64 if subtitle else 52, b=10),
        hovermode="x unified", showlegend=True,
        legend=dict(x=0.01 if annotate_end else 0.99, y=0.98, xanchor="left" if annotate_end else "right", yanchor="top",
                    bgcolor=box_bg, bordercolor=frame, borderwidth=1, font=dict(size=11)),
        hoverlabel=dict(bgcolor=HOVER_BG, bordercolor=ACCENT, font=dict(family=FONT, color=TEXT)),
    )
    gc = "rgba(15,23,42,0.10)" if not DARK else GRID
    fig.update_xaxes(showgrid=True, gridcolor=gc, zeroline=False, showline=True, linecolor=frame, mirror=True, ticks="outside",
                     title=xtitle() or "Date", title_font=dict(color=TEXT))
    fig.update_yaxes(showgrid=True, gridcolor=gc, zeroline=False, showline=True, linecolor=frame, mirror=True, ticks="outside",
                     title=f"{q} ({unit})" if unit else q, title_font=dict(color=TEXT), rangemode="tozero" if np.nanmin(data) >= 0 else "normal")
    if X_YEARS:
        tm = float(np.max(t))
        fig.update_xaxes(range=[-0.04 * tm, tm * (1.14 if annotate_end else 1.0)] if annotate_end else [0, tm],
                         dtick=1 if tm <= 15 else None)
    elif annotate_end:
        fig.update_layout(margin=dict(r=90))
    return fig


def fan(t, data, start, color, title, unit, n_traces=0, subtitle=None, height=420, annotate_end=False,
        annotate_peak=False, hline=None, quantity=None, force_modern=False):
    if PROFILE_CLASSIC and not force_modern:
        return classic_fan(t, data, start, color, title, unit, subtitle, height, annotate_end, annotate_peak, hline, quantity)
    data = np.asarray(data, dtype=float)
    x = xvals(t, start)
    p90, p50, p10 = np.percentile(data, [10, 50, 90], axis=0)
    fig = go.Figure()
    if n_traces:
        idx = np.linspace(0, len(data) - 1, min(n_traces, len(data))).astype(int)
        for k in idx:
            fig.add_trace(go.Scatter(x=x, y=data[k], mode="lines", line=dict(color=rgba(color, 0.18), width=1),
                                     hoverinfo="skip", showlegend=False))
    lo, hi = np.minimum(p90, p10), np.maximum(p90, p10)
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=rgba(color, 0.20), name="P90–P10 band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=p10, mode="lines", line=dict(color=P10C, width=1.6, dash="dot"), name="P10"))
    fig.add_trace(go.Scatter(x=x, y=p50, mode="lines", line=dict(color=color, width=3.2), name="P50"))
    fig.add_trace(go.Scatter(x=x, y=p90, mode="lines", line=dict(color=P90C, width=1.6, dash="dot"), name="P90"))
    if annotate_end:
        for v, c, lab in ((p90[-1], P90C, "P90"), (p50[-1], color, "P50"), (p10[-1], P10C, "P10")):
            fig.add_annotation(x=x[-1], y=v, text=f"<b>{lab} {v:,.1f}</b>", showarrow=False, xanchor="left",
                               xshift=6, font=dict(color=c, size=11))
    if annotate_peak:
        k = int(np.argmax(p50))
        fig.add_annotation(x=x[k], y=p50[k], text=f"P50 peak {p50[k]:,.1f}", showarrow=True, arrowhead=0,
                           arrowcolor=MUTED, ax=0, ay=-34, font=dict(color=TEXT, size=11),
                           bgcolor="rgba(15,23,42,0.85)" if DARK else "rgba(255,255,255,0.92)", bordercolor=color, borderpad=4)
    if hline is not None:
        val, lab, col = hline
        fig.add_hline(y=val, line=dict(color=col, dash="dash", width=1.4), annotation_text=lab,
                      annotation_font_color=col, annotation_position="top left")
    style(fig, title, unit, xtitle(), height=height, subtitle=subtitle)
    fig.update_traces(hovertemplate="%{y:,.2f}")
    if annotate_end:
        fig.update_layout(margin=dict(r=80))
    return fig


SCHEME_ORDER = ["Peripheral", "Down-dip", "Direct line", "Staggered line", "5-spot", "Inv. 7-spot", "Inv. 9-spot",
                "Dispersed", "Custom"]


def scheme_color(short):
    return SERIES[SCHEME_ORDER.index(short) % len(SERIES)] if short in SCHEME_ORDER else MUTED


def lines(t, start, series, title, unit, height=400, subtitle=None, dashes=None, colors=None):
    x = xvals(t, start)
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        col = (colors or {}).get(name, SERIES[k % len(SERIES)])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name,
                                 line=dict(color=col, width=2.6, dash=(dashes or {}).get(name, "solid"))))
    style(fig, title, unit, xtitle(), height=height, subtitle=subtitle)
    if len(series) > 3:  # many series: legend under the plot so it never collides with the title
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
                          margin=dict(b=70))
    fig.update_traces(hovertemplate="%{y:,.2f}")
    return fig


# ---- distributions -----------------------------------------------------------
def histogram(values, color, title, unit, height=360, bins=40):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig = go.Figure(go.Histogram(x=v, nbinsx=bins, marker=dict(color=rgba(color, 0.75), line=dict(color=color, width=0.6)),
                                 hovertemplate=f"%{{x:,.2f}} {unit}<br>%{{y}} runs<extra></extra>"))
    if len(v):
        for q, c, lab in zip(np.percentile(v, [10, 50, 90]), (P90C, P50C, P10C), ("P90", "P50", "P10")):
            fig.add_vline(x=q, line=dict(color=c, dash="dash", width=1.6), annotation_text=f"{lab} {q:,.2f}",
                          annotation_font_color=c, annotation_position="top")
    style(fig, title, "Frequency", unit, height=height, legend=False)
    fig.update_layout(hovermode="closest", bargap=0.04)
    return fig


def exceedance(values, color, title, unit, height=400, compare=None):
    """Probability-of-exceedance (S-curve). P90 = 90% chance of exceeding."""
    fig = go.Figure()
    sets = [("Result", values, color)] + list(compare or [])
    for k, (name, vals, col) in enumerate(sets):
        v = np.sort(np.asarray(vals, dtype=float))[::-1]
        p = np.linspace(0, 100, len(v))
        fig.add_trace(go.Scatter(x=v, y=p, mode="lines", line=dict(color=col, width=3), name=name,
                                 fill="tozeroy" if k == 0 else None, fillcolor=rgba(col, 0.08),
                                 hovertemplate=f"%{{x:,.2f}} {unit}<br>%{{y:.0f}}% chance to exceed<extra></extra>"))
    v = np.asarray(values, dtype=float)
    for q, prob, c, lab in zip(np.percentile(v, [10, 50, 90]), (90, 50, 10), (P90C, P50C, P10C), ("P90", "P50", "P10")):
        fig.add_trace(go.Scatter(x=[q], y=[prob], mode="markers+text", marker=dict(size=11, color=c, line=dict(color=EDGE, width=2)),
                                 text=[f"  {lab} {q:,.1f}"], textposition="middle right", textfont=dict(color=c),
                                 showlegend=False, hoverinfo="skip"))
    style(fig, title, "Probability of exceeding (%)", unit, height=height, legend=bool(compare))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    return fig


# ---- wells -------------------------------------------------------------------
def _gradient(n):
    """Cyan -> violet -> pink ramp for n layers (oldest well = cyan)."""
    stops = [(34, 211, 238), (139, 92, 246), (244, 114, 182)]
    out = []
    for k in range(n):
        f = k / max(n - 1, 1) * (len(stops) - 1)
        i = min(int(f), len(stops) - 2)
        r = f - i
        c = [int(stops[i][j] + (stops[i + 1][j] - stops[i][j]) * r) for j in range(3)]
        out.append("#%02X%02X%02X" % tuple(c))
    return out


def stacked_wells(t, start, well_prod, names, title, unit, height=440):
    """Layer-cake chart: one band per producer in drilling order, coloured along a gradient."""
    x = xvals(t, start)
    wp = np.asarray(well_prod)
    cols = _gradient(len(wp))
    fig = go.Figure()
    for i in range(len(wp)):
        fig.add_trace(go.Scatter(x=x, y=wp[i], name=names[i], stackgroup="w", mode="lines",
                                 line=dict(width=0.5, color=rgba(cols[i], 0.9)), fillcolor=rgba(cols[i], 0.70),
                                 hovertemplate=f"{names[i]}: %{{y:,.2f}}<extra></extra>"))
    style(fig, title, unit, xtitle(), height=height, legend=False,
          subtitle="One layer per producer, coloured by drilling order (first = cyan, last = pink)")
    fig.update_layout(hovermode="closest")
    return fig


def gantt(schedule, start, title, height=None):
    kinds = {"P": ("Producer", OIL), "WI": ("Water injector", WATER), "GI": ("Gas injector", GINJ)}
    fig = go.Figure()
    seen = set()
    rows = list(reversed(schedule))
    for w in rows:
        name = str(w["well"])
        k = "WI" if name.startswith("WI") else "GI" if name.startswith("GI") else "P"
        lab, col = kinds[k]
        s = start + timedelta(days=w["start"] * 365.25)
        e = start + timedelta(days=max(w["end"], w["start"]) * 365.25)
        fig.add_trace(go.Bar(
            y=[name], x=[(e - s).total_seconds() * 1000], base=[s], orientation="h",
            marker=dict(color=rgba(col, 0.85), line=dict(color=col, width=1)), name=lab,
            showlegend=lab not in seen, legendgroup=lab,
            hovertemplate=f"<b>{name}</b><br>{s:%Y-%m-%d} → {e:%Y-%m-%d}<br>{(e - s).days / 365.25:.1f} yr"
                          + (f"<br>qi {w['rate']:.2f}" if "rate" in w else "") + "<extra></extra>"))
        seen.add(lab)
    style(fig, title, None, None, height=height or max(300, 16 * len(schedule) + 120))
    fig.update_xaxes(type="date")
    fig.update_layout(barmode="overlay", hovermode="closest", bargap=0.25)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=9))
    return fig


# ---- tables-as-charts --------------------------------------------------------
def annual_combo(years, rate_p, incr_p, rate_unit, incr_unit, title, color):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for (lab, c), v in zip(((" P90", P90C), (" P50", color), (" P10", P10C)), rate_p):
        fig.add_trace(go.Bar(x=years, y=v, name="Rate" + lab, marker=dict(color=rgba(c, 0.8))), secondary_y=False)
    for (lab, c), v in zip(((" P90", P90C), (" P50", color), (" P10", P10C)), incr_p):
        fig.add_trace(go.Scatter(x=years, y=v, name="Incremental" + lab, mode="lines+markers",
                                 line=dict(color=c, width=2, dash="dot")), secondary_y=True)
    style(fig, title, None, "Project year", height=440)
    fig.update_yaxes(title_text=rate_unit, secondary_y=False)
    fig.update_yaxes(title_text=incr_unit, secondary_y=True, showgrid=False)
    fig.update_layout(barmode="group", bargap=0.18)
    return fig


def tornado(results, title, unit):
    items = sorted(results.items(), key=lambda kv: abs(kv[1]["upside"]) + abs(kv[1]["downside"]))
    names = [k.replace("_", " ").title() for k, _ in items]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=[v["downside"] for _, v in items], orientation="h", name="Low value",
                         marker=dict(color=rgba(P90C, 0.85))))
    fig.add_trace(go.Bar(y=names, x=[v["upside"] for _, v in items], orientation="h", name="High value",
                         marker=dict(color=rgba(OIL, 0.85))))
    style(fig, title, None, f"Change in {unit}", height=380)
    fig.update_layout(barmode="overlay", hovermode="closest")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    return fig


def waterfall(labels, values, title, unit="MM$"):
    measure = ["relative"] * (len(values) - 1) + ["total"]
    fig = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measure, connector=dict(line=dict(color=AXIS)),
        increasing=dict(marker=dict(color=OIL)), decreasing=dict(marker=dict(color=P90C)),
        totals=dict(marker=dict(color=ACCENT)), texttemplate="%{y:,.0f}", textposition="outside"))
    style(fig, title, unit, None, height=420, legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def cash_profile(years, cash, cum_disc, title):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    cols = [rgba(OIL, 0.8) if v >= 0 else rgba(P90C, 0.8) for v in cash]
    fig.add_trace(go.Bar(x=years, y=cash, marker=dict(color=cols), name="Annual cash flow"), secondary_y=False)
    fig.add_trace(go.Scatter(x=years, y=cum_disc, mode="lines+markers", line=dict(color=CASH, width=3),
                             name="Cumulative discounted"), secondary_y=True)
    style(fig, title, None, "Project year (0 = up-front CAPEX)", height=420)
    fig.update_yaxes(title_text="MM$ / year", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative NPV (MM$)", secondary_y=True, showgrid=False)
    return fig


# ---- injection scheme sketch ------------------------------------------------
def scheme_points(name):
    P, I = [], []
    if name.startswith("Peripheral"):
        th = np.linspace(0, 2 * np.pi, 13)[:-1]
        I = [(1.6 * np.cos(a), 1.1 * np.sin(a)) for a in th]
        P = [(x, y) for x in np.linspace(-1.0, 1.0, 4) for y in np.linspace(-0.55, 0.55, 3)]
    elif name.startswith("Down-dip"):
        I = [(x, -1.2) for x in np.linspace(-1.5, 1.5, 7)]
        P = [(x, y) for x in np.linspace(-1.3, 1.3, 5) for y in (0.0, 0.7)]
    elif name.startswith("Direct line"):
        for r in range(4):
            for c in range(5):
                (I if r % 2 == 0 else P).append((c * 0.8 - 1.6, r * 0.8 - 1.2))
    elif name.startswith("Staggered"):
        for r in range(4):
            for c in range(5):
                (I if r % 2 == 0 else P).append((c * 0.8 - 1.6 + (0.4 if r % 2 else 0), r * 0.8 - 1.2))
    elif name.startswith("5-spot"):
        for r in range(5):
            for c in range(5):
                (I if (r + c) % 2 == 0 else P).append((c * 0.7 - 1.4, r * 0.7 - 1.4))
    elif name.startswith("Inverted 7"):
        for r in range(5):
            for c in range(6):
                (I if (c + (r % 2)) % 3 == 0 else P).append((c * 0.6 - 1.5 + (0.3 if r % 2 else 0), r * 0.52 - 1.04))
    elif name.startswith("Inverted 9"):
        for r in range(5):
            for c in range(5):
                (I if (r % 2 == 1 and c % 2 == 1) else P).append((c * 0.7 - 1.4, r * 0.7 - 1.4))
    elif name.startswith("Dispersed"):
        pts = np.random.RandomState(7).uniform(-1.5, 1.5, size=(18, 2))
        P, I = [tuple(p) for p in pts[:12]], [tuple(p) for p in pts[12:]]
    return P, I


def scheme_sketch(name, title=None, height=260):
    P, I = scheme_points(name)
    fig = go.Figure()
    if name.startswith("Peripheral"):
        th = np.linspace(0, 2 * np.pi, 120)
        fig.add_trace(go.Scatter(x=1.6 * np.cos(th), y=1.1 * np.sin(th), mode="lines",
                                 line=dict(color=rgba(WATER, 0.6), dash="dash"), hoverinfo="skip", showlegend=False))
    if name.startswith("Down-dip"):
        fig.add_hline(y=-1.45, line=dict(color=rgba(WATER, 0.6), dash="dash"))
        fig.add_annotation(x=-1.5, y=1.15, text="up-dip ↑", showarrow=False, font=dict(color=MUTED, size=10))
    if P:
        fig.add_trace(go.Scatter(x=[p[0] for p in P], y=[p[1] for p in P], mode="markers", name="Producer",
                                 marker=dict(symbol="circle", size=11, color=OIL, line=dict(color=EDGE, width=1.5))))
    if I:
        fig.add_trace(go.Scatter(x=[p[0] for p in I], y=[p[1] for p in I], mode="markers", name="Injector",
                                 marker=dict(symbol="triangle-up", size=13, color=WATER, line=dict(color=EDGE, width=1.5))))
    if not P and not I:
        fig.add_annotation(x=0, y=0, text="Custom layout", showarrow=False, font=dict(color=MUTED))
    style(fig, title, None, None, height=height, legend=False)
    fig.update_xaxes(visible=False, range=[-2, 2])
    fig.update_yaxes(visible=False, scaleanchor="x", range=[-1.8, 1.6])
    fig.update_layout(hovermode=False, margin=dict(l=0, r=0, t=36 if title else 0, b=0))
    return fig


def comparison_bars(rows, unit):
    rows = sorted(rows, key=lambda r: r["Cum P50"])
    y = [r["Scheme"] for r in rows]
    p50 = np.array([r["Cum P50"] for r in rows])
    lo = p50 - np.array([r["Cum P90"] for r in rows])
    hi = np.array([r["Cum P10"] for r in rows]) - p50
    fig = go.Figure(go.Bar(y=y, x=p50, orientation="h", marker=dict(color=[rgba(scheme_color(n), 0.85) for n in y]),
                           error_x=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=MUTED, thickness=1.5, width=6),
                           text=[f"{v:,.1f}" for v in p50], textposition="inside", insidetextanchor="start",
                           textfont=dict(color="#0B1222" if DARK else "#FFFFFF", size=12),
                           hovertemplate="%{y}: P50 %{x:,.1f} " + unit + "<extra></extra>"))
    style(fig, "Cumulative oil by scheme", None, f"{unit}  (bar = P50, whiskers = P90–P10)", height=420, legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def bubble_tradeoff(rows, xkey, ykey, skey, xlab, ylab, title):
    fig = go.Figure()
    for k, r in enumerate(rows):
        c = scheme_color(r["Scheme"])
        fig.add_trace(go.Scatter(x=[r[xkey]], y=[r[ykey]], mode="markers+text", text=[r["Scheme"]],
                                 textposition="top center", name=r["Scheme"],
                                 marker=dict(size=14 + 3 * np.sqrt(max(r[skey], 0)), color=rgba(c, 0.8),
                                             line=dict(color=c, width=2))))
    style(fig, title, ylab, xlab, height=440, legend=False)
    fig.update_layout(hovermode="closest")
    return fig


# ---- generic x-y (PVT, relperm, material balance) -----------------------------
def xy(series, title, xlab, ylab, height=380, subtitle=None, colors=None, dashes=None, widths=None, modes=None,
       vlines=None, hlines=None, legend_inside=False, logy=False, markers=None):
    """series: {name: (x, y)}. vlines/hlines: [(value, label, color)]."""
    fig = go.Figure()
    for k, (name, (xv, yv)) in enumerate(series.items()):
        col = (colors or {}).get(name, SERIES[k % len(SERIES)])
        mode = (modes or {}).get(name, "lines")
        fig.add_trace(go.Scatter(x=np.asarray(xv), y=np.asarray(yv), mode=mode, name=name,
                                 line=dict(color=col, width=(widths or {}).get(name, 2.4), dash=(dashes or {}).get(name, "solid")),
                                 marker=dict(size=(markers or {}).get(name, 7), color=col, line=dict(color=EDGE, width=1)),
                                 hovertemplate=f"{name}<br>{xlab}: %{{x:,.3g}}<br>{ylab}: %{{y:,.4g}}<extra></extra>"))
    style(fig, title, ylab, xlab, height=height, subtitle=subtitle)
    fig.update_layout(hovermode="closest")
    if not legend_inside:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="left", x=0), margin=dict(b=72))
    else:
        fig.update_layout(legend=dict(orientation="v", x=0.99, y=0.98, xanchor="right", yanchor="top",
                                      bgcolor="rgba(255,255,255,0.85)" if not DARK else "rgba(15,23,42,0.85)",
                                      bordercolor=GRID, borderwidth=1))
    frame = "#334155" if not DARK else "rgba(148,163,184,0.55)"
    fig.update_xaxes(showline=True, linecolor=frame, mirror=True, ticks="outside")
    fig.update_yaxes(showline=True, linecolor=frame, mirror=True, ticks="outside", type="log" if logy else None)
    for val, lab, col in (vlines or []):
        fig.add_vline(x=val, line=dict(color=col, dash="dash", width=1.3), annotation_text=lab, annotation_font_color=col,
                      annotation_position="top right")
    for val, lab, col in (hlines or []):
        fig.add_hline(y=val, line=dict(color=col, dash="dash", width=1.3), annotation_text=lab, annotation_font_color=col,
                      annotation_position="top left")
    return fig


def stacked_area(x, series, title, ylab, xlab=None, height=380, colors=None, line=None, subtitle=None):
    """series: {name: y}; optional line=(name, y, color) drawn on top."""
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        col = (colors or {}).get(name, SERIES[k % len(SERIES)])
        fig.add_trace(go.Scatter(x=x, y=y, name=name, stackgroup="s", mode="lines", line=dict(width=0.6, color=col),
                                 fillcolor=rgba(col, 0.55), hovertemplate=f"{name}: %{{y:,.3g}}<extra></extra>"))
    if line is not None:
        fig.add_trace(go.Scatter(x=x, y=line[1], name=line[0], mode="lines", line=dict(color=line[2], width=2.6, dash="dash")))
    style(fig, title, ylab, xlab, height=height, subtitle=subtitle)
    return fig
