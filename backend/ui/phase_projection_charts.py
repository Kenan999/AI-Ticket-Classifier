"""Phase projection charts for the LLM Configuration page: UMAP scatter + parallel coordinates.

Left sidebar sliders (temperature, max tokens, retries per phase; concurrency) drive both charts.
All values are projections from measured V3 Final 1800 baselines (ratio model, see
backend/llm_usage_comparison/phase_projection.py). Nothing here sends a request or writes a file.
"""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from backend.llm_usage_comparison import phase_projection as pp

TOKEN_CHOICES = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
LABELS = [pp.PHASE_LABEL[k] for k in pp.PHASES]
# Soft tones; phase 1 is the faintest, phase 3 the most present (still gentle).
COLORS = ["#8fa3b8", "#8ecae6", "#a5b4fc"]
LINE_OPACITY = [0.16, 0.42, 0.85]
POINT_OPACITY = [0.40, 0.70, 0.95]
LINE_WIDTH = [0.8, 1.1, 1.5]
MUTED = "#7f93a8"
AXIS_NAMES = {"accuracy": "Genauigkeit", "time": "Zeit", "cost": "Kosten", "failure_rate": "Fehlerrate"}
KEY = "phaseproj-"


def _fmt(metric, value):
    if metric == "accuracy":
        return f"{value:.2%}"
    if metric == "time":
        return f"{value:.4f} s / Ticket"
    if metric == "cost":
        return "$0 (lokal)" if value == 0 else f"${value:.7f} / Ticket"
    return f"{value:.4%}"


def _style_css():
    st.markdown("""<style>
    [class*="st-key-phaseproj-charts"] [data-testid="stVegaLiteChart"] {
        background:transparent;border:none;
    }
    [class*="st-key-phaseproj-charts"] {padding:.6rem .4rem 0;}
    .phaseproj-title {font-size:.92rem;font-weight:600;color:#cfe3f1;margin:1.1rem 0 .1rem;}
    .phaseproj-sub {font-size:.74rem;color:#7f93a8;margin:0 0 .6rem;}
    </style>""", unsafe_allow_html=True)


def _reset():
    base = pp.load_baselines()
    for ph, c in base["defaults"].items():
        st.session_state[KEY + ph + "-t"] = float(c["temperature"])
        st.session_state[KEY + ph + "-m"] = int(c["max_tokens"])
        st.session_state[KEY + ph + "-r"] = int(c["retries"])
    st.session_state[KEY + "conc"] = 1
    st.session_state[KEY + "qwen"] = True


def sidebar_controls():
    """Sliders in the left sidebar; returns (cfg, concurrency, qwen_keep_saved)."""
    base = pp.load_baselines()
    cfg = {}
    with st.sidebar:
        st.markdown("""<style>
        [data-testid="stAppDeployButton"],
        .stAppDeployButton { display: none !important; }
        footer, [data-testid="stFooter"] { display: none !important; }
        [data-testid="stDecoration"] { display: none !important; }
        /* "Made with Streamlit v…" line under the menu; keep the menu itself. */
        [data-testid="stMainMenuList"] + div { display: none !important; }
        </style>""", unsafe_allow_html=True)
        for ph in reversed(pp.PHASES):  # Phase 3 first: the measured reference
            d = base["defaults"][ph]
            with st.expander(pp.PHASE_LABEL[ph], expanded=(ph == "phase3")):
                cfg[ph] = {
                    "temperature": st.slider("Temperatur", 0.0, 2.0, float(d["temperature"]), 0.05,
                                             key=KEY + ph + "-t"),
                    "max_tokens": st.select_slider("Max. Tokens", options=TOKEN_CHOICES,
                                                   value=int(d["max_tokens"]), key=KEY + ph + "-m"),
                    "retries": st.slider("Wiederholungen", 0, 4, int(d["retries"]), 1,
                                         key=KEY + ph + "-r"),
                }
        conc = st.slider("Gleichzeitige Anfragen", 1, 3, 1, 1, key=KEY + "conc",
                         help="Latenz × c^b, b aus der Dauer-gegen-Batchgröße-Anpassung (Proxy, keine echten Parallelläufe).")
        qwen = st.checkbox("Qwen3 behält gespeicherte T = 0,45 in Phase 3", value=True, key=KEY + "qwen")
        st.button("Zurücksetzen", key=KEY + "reset", on_click=_reset, use_container_width=True)
    return cfg, conc, qwen


@st.cache_data(show_spinner=False)
def _embedding(cfg_json, conc, qwen, mtime):
    rows = pp.project_all(json.loads(cfg_json), conc, qwen)
    coords, method = pp.embed_2d(rows)
    return coords, method


def _layout(cfg, conc, qwen):
    """Embedding for the current sliders, rotated onto the default-config layout so it stays recognisable."""
    base = pp.load_baselines()
    mtime = pp.BASELINES.stat().st_mtime
    coords, method = _embedding(json.dumps(cfg, sort_keys=True), conc, qwen, mtime)
    ref, _ = _embedding(json.dumps(base["defaults"], sort_keys=True), 1, True, mtime)
    return pp.align(coords, ref), method


def _phase_color(legend=True):
    return alt.Color(
        "Phase:N", sort=LABELS, scale=alt.Scale(domain=LABELS, range=COLORS),
        legend=alt.Legend(title=None, orient="top", labelColor=MUTED, labelFontSize=10, symbolSize=60,
                          symbolType="circle", padding=0, offset=4) if legend else None)


def _finish(chart, height):
    return (chart.properties(height=height, background="transparent",
                             padding={"left": 8, "right": 18, "top": 6, "bottom": 6})
            .configure_view(stroke=None, fill="transparent")
            .configure_axis(grid=False, domain=False, ticks=False, labelColor=MUTED, labelFontSize=10)
            .configure_legend(labelColor=MUTED, titleColor=MUTED))


def umap_chart(rows, coords, height=420):
    df = pd.DataFrame({
        "Modell": [r["model"] for r in rows], "Phase": [r["phase"] for r in rows],
        "x": coords[:, 0], "y": coords[:, 1],
        "Genauigkeit": [_fmt("accuracy", r["accuracy"]) for r in rows],
        "Zeit": [_fmt("time", r["time"]) for r in rows],
        "Kosten": [_fmt("cost", r["cost"]) for r in rows],
        "Fehlerrate": [_fmt("failure_rate", r["failure_rate"]) for r in rows],
        "Basis": [r["tag"] for r in rows],
    })
    pad = 0.08 * max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1e-9)
    xs = alt.Scale(domain=[coords[:, 0].min() - pad, coords[:, 0].max() + pad], nice=False)
    ys = alt.Scale(domain=[coords[:, 1].min() - pad, coords[:, 1].max() + pad], nice=False)
    enc = dict(x=alt.X("x:Q", scale=xs, axis=None), y=alt.Y("y:Q", scale=ys, axis=None))
    tip = [alt.Tooltip(c + ":N") for c in ("Modell", "Phase", "Genauigkeit", "Zeit", "Kosten", "Fehlerrate", "Basis")]
    pts = alt.Chart(df).mark_circle(size=130, stroke="#0b1b2b", strokeWidth=0.8).encode(
        **enc, color=_phase_color(),
        opacity=alt.Opacity("Phase:N", scale=alt.Scale(domain=LABELS, range=POINT_OPACITY), legend=None),
        tooltip=tip)
    names = alt.Chart(df[df["Phase"] == LABELS[2]]).mark_text(
        dx=9, align="left", fontSize=9, color=MUTED, opacity=0.8).encode(**enc, text="Modell:N")
    return _finish(alt.layer(pts, names), height)


def parcoords_chart(rows, height=420):
    u = pp.unit_axes(rows)
    recs = []
    for i, r in enumerate(rows):
        for j, m in enumerate(pp.METRICS):
            recs.append({"Modell": r["model"], "Phase": r["phase"], "Serie": r["model"] + "|" + r["phase"],
                         "Achse": AXIS_NAMES[m], "Wert": float(u[i, j]), "Messwert": _fmt(m, r[m]),
                         "Basis": r["tag"]})
    df = pd.DataFrame(recs)
    order = [AXIS_NAMES[m] for m in pp.METRICS]
    xscale = alt.Scale(domain=order, padding=0.15)
    x = alt.X("Achse:N", sort=order, scale=xscale,
              axis=alt.Axis(labelAngle=0, labelPadding=10, orient="top", labelFontSize=11))
    y = alt.Y("Wert:Q", scale=alt.Scale(domain=[-0.03, 1.03], nice=False), axis=None)
    tip = [alt.Tooltip("Modell:N"), alt.Tooltip("Phase:N"), alt.Tooltip("Achse:N"),
           alt.Tooltip("Messwert:N"), alt.Tooltip("Basis:N")]
    lines = alt.Chart(df).mark_line(interpolate="monotone").encode(
        x=x, y=y, color=_phase_color(), detail="Serie:N",
        opacity=alt.Opacity("Phase:N", scale=alt.Scale(domain=LABELS, range=LINE_OPACITY), legend=None),
        strokeWidth=alt.StrokeWidth("Phase:N", scale=alt.Scale(domain=LABELS, range=LINE_WIDTH), legend=None))
    dots = alt.Chart(df).mark_circle(size=22).encode(
        x=x, y=y, color=_phase_color(legend=False),
        opacity=alt.Opacity("Phase:N", scale=alt.Scale(domain=LABELS, range=[0.0, 0.3, 0.9]), legend=None))
    # Near-invisible, larger hit targets so even the faint Phase 1 lines show a tooltip.
    hits = alt.Chart(df).mark_circle(size=90, opacity=0.001).encode(x=x, y=y, tooltip=tip)
    rules = alt.Chart(pd.DataFrame({"Achse": order})).mark_rule(color="#2a4157", strokeWidth=0.6).encode(
        x=alt.X("Achse:N", sort=order, scale=xscale, axis=None))
    return _finish(alt.layer(rules, lines, dots, hits), height)


def render_sidebar():
    """Sidebar phase sliders only; used while the main page is a clean slate."""
    sidebar_controls()


def render_charts():
    """Call at the end of the LLM Configuration page; draws sidebar controls and both charts."""
    _style_css()
    cfg, conc, qwen = sidebar_controls()
    rows = pp.project_all(cfg, conc, qwen)
    st.markdown(
        '<div class="ops-chart-heading">Phasenprojektion · Modellprofile'
        '<span>8 Modelle × 3 Phasen · geschätzt aus gemessener V3-Basis</span></div>',
        unsafe_allow_html=True)
    with st.container(key="phaseproj-charts"):
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown('<div class="phaseproj-title">Ähnlichkeit der Profile</div>', unsafe_allow_html=True)
            with st.spinner("Berechne UMAP-Einbettung (beim ersten Start einige Sekunden)"):
                coords, method = _layout(cfg, conc, qwen)
            sub = ("UMAP 2D · n_neighbors=5 · random_state=42 · Punkt = Modell × Phase, nah beieinander = ähnliches "
                   "Profil aus Genauigkeit, Zeit, Kosten, Fehlerrate" if method == "UMAP" else
                   "UMAP nicht verfügbar – PCA-Projektion (numpy) · Punkt = Modell × Phase")
            st.markdown(f'<div class="phaseproj-sub">{sub}</div>', unsafe_allow_html=True)
            st.altair_chart(umap_chart(rows, coords), width="stretch", theme=None, key="phaseproj-umap")
        with right:
            st.markdown('<div class="phaseproj-title">Parallelkoordinaten</div>', unsafe_allow_html=True)
            st.markdown('<div class="phaseproj-sub">Eine Linie pro Modell × Phase · oben = besser auf jeder Achse '
                        '(Zeit, Kosten, Fehlerrate invertiert, Zeit und Kosten logarithmisch)</div>',
                        unsafe_allow_html=True)
            st.altair_chart(parcoords_chart(rows), width="stretch", theme=None, key="phaseproj-parcoords")
    measured = sum(r["tag"] == "gemessen" for r in rows)
    st.caption(
        "Phase 1 und 2 sind immer Projektionen, keine Messläufe. Phase 3 gilt nur in der unveränderten "
        f"Referenzkonfiguration bei 1 Anfrage als gemessen ({measured} von {len(rows)} Punkten gerade). "
        "Basis: gemessener V3-Final-1800-Lauf; Gemini 3.5 aus dem gemessenen Nachlauf vom 27. Nov. "
        "Nebenläufigkeit nutzt einen Proxy-Exponenten."
    )
