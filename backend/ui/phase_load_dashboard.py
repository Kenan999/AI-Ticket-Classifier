"""Embed the Desktop phase-load dashboard inside AI Operations / LLM Configuration.

Only the presentation template and the already checked-in V3 baseline snapshot
are needed. Evaluation exports, logs, observation databases, and API credentials
stay outside Git. All three phases are projections, not new load-test results.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import streamlit as st
from plotly.offline import get_plotlyjs

from backend.llm_usage_comparison.phase_projection import load_baselines

TEMPLATE = Path(__file__).with_name("phase_load_component.html")
TOKEN_CHOICES = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
# Cost and energy represent one mutually exclusive 10% resource criterion:
# API costs for cloud providers; estimated electricity for local models.
WEIGHTS = {"accuracy": 0.70, "time": 0.10, "resource": 0.10, "failure_rate": 0.10}


@lru_cache(maxsize=1)
def _plotly_javascript() -> str:
    return get_plotlyjs()


def _default_controls(base: dict) -> dict:
    return {"phase3": dict(base["defaults"]["phase3"]),
            "concurrency": 1, "qwen_keep": True, "energy_active_w": 30}


def _reset_sidebar() -> None:
    base = load_baselines()
    defaults = _default_controls(base)
    for key, value in defaults["phase3"].items():
        st.session_state["phase3_" + key] = value
    st.session_state["phase3_concurrency"] = defaults["concurrency"]
    st.session_state["phase3_qwen_keep"] = defaults["qwen_keep"]
    st.session_state["phase3_energy_active_w"] = defaults["energy_active_w"]


def sidebar_controls(base: dict) -> dict:
    """Native, collapsible Streamlit controls, matching Evaluation."""
    defaults = base["defaults"]["phase3"]
    with st.sidebar:
        st.header("Steuerung")
        st.subheader("Phase 3")
        temperature = st.slider("Temperatur", min_value=0.0, max_value=2.0,
                                value=float(defaults["temperature"]), step=0.05,
                                key="phase3_temperature")
        max_tokens = st.select_slider("Maximale Token", options=TOKEN_CHOICES,
                                      value=defaults["max_tokens"], key="phase3_max_tokens")
        retries = st.slider("Wiederholungen", 0, 5, defaults["retries"],
                            key="phase3_retries")
        concurrency = st.radio("Gleichzeitige Anfragen", options=[1, 2, 3],
                               horizontal=True, key="phase3_concurrency")
        qwen = st.checkbox("Qwen3: gespeicherte Temperatur 0,45 in Phase 3 beibehalten",
                           value=True, key="phase3_qwen_keep")
        st.subheader("Energieverbrauch (nur lokale LLMs)")
        energy_active_w = st.slider(
            "Angenommene Leistungsaufnahme (W)", 5, 150, 30, 5,
            key="phase3_energy_active_w",
            help="Nur eine veränderbare Geräteannahme, keine gemessene Leistung. "
                 "Stromverbrauch = 30 W (Startannahme) × Laufzeit / 3.600. "
                 "Cloud-Modelle haben keinen lokalen Energiewert.",
        )
        st.caption("Schätzung in Wh/Ticket: Leistung × Modelllaufzeit / 3.600. "
                   "Bei mehreren gleichzeitigen Anfragen wird keine zusätzliche "
                   "Energiewirkung angenommen; dafür fehlen Messdaten.")
        st.button("Zurücksetzen", on_click=_reset_sidebar, use_container_width=True)
        st.caption("Berechnung: Vorschau aus den gemessenen V3-Referenzwerten")
    return {"phase3": {"temperature": temperature, "max_tokens": max_tokens,
                        "retries": retries}, "concurrency": concurrency,
            "qwen_keep": qwen, "energy_active_w": energy_active_w}


def component_html(streamlit_theme: str = "auto", controls: dict | None = None) -> str:
    """Return a fully offline Plotly dashboard with the eight measured baselines.

    All controls update projected results in the iframe; they never contact an
    LLM provider, write files, or change actual inference settings.
    """
    base = load_baselines()
    payload = {
        "models": base["models"], "weights": WEIGHTS,
        "defaults": base["defaults"],
        "ref_max_tokens": base["ref_max_tokens"],
        "ref_retries": base["ref_retries"],
        "token_choices": TOKEN_CHOICES, "streamlit_theme": streamlit_theme,
        "controls": controls if controls is not None else _default_controls(base),
    }
    if len(payload["models"]) != 8:
        raise ValueError("Phase-load dashboard requires eight reference models")
    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count("/*__PLOTLY_JS__*/") != 1 or html.count("/*__DATA__*/") != 1:
        raise ValueError("Dashboard HTML template placeholders have changed")
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return html.replace("/*__PLOTLY_JS__*/", _plotly_javascript()).replace("/*__DATA__*/", serialized)


def render():
    """Keep shared top navigation visible; display the original interactive app."""
    # Size the embedded dashboard to the actual browser viewport. Previously
    # min(900px, ...) capped it at 900px even on large Safari windows, leaving
    # the bottom hundreds of pixels unused. The Streamlit element container
    # must grow too, otherwise the iframe overflows its 810px layout slot.
    st.html("""<style>
    :root { --phase-load-height: max(230px, calc(100dvh - 202px)); }
    @media (min-width: 768px) {
      :root { --phase-load-height: max(230px, calc(100dvh - 238px)); }
    }
    iframe[data-testid="stIFrame"],
    div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
      height: var(--phase-load-height) !important;
      min-height: 0 !important;
    }
    </style>""")
    st.set_page_config(page_title="LLM Configuration", layout="wide",
                       initial_sidebar_state="collapsed")
    base = load_baselines()
    controls = sidebar_controls(base)
    st.title("LLM Configuration")
    selected = st.context.theme.get("type") or "auto"
    st.iframe(component_html(selected, controls), height=810)


if __name__ == "__main__":
    render()
