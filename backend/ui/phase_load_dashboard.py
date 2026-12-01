"""Embed the Desktop phase-load dashboard inside AI Operations / LLM Configuration.

Only the presentation template and the already checked-in V3 baseline snapshot
are needed. Evaluation exports, logs, observation databases, and API credentials
stay outside Git. All three phases are projections, not new load-test results.
"""
from __future__ import annotations

import json
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3

import streamlit as st
from plotly.offline import get_plotlyjs

from backend.llm_usage_comparison.phase_projection import load_baselines
from backend.llm_usage_comparison.reference_evidence import (
    verified_v3_models, saved_http_runs,
)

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


def _saved_parallel_runs() -> tuple[dict | None, dict | None]:
    """Read the latest and the highest-throughput fully successful real tests.

    These measurements are independent from the projected Phase-3 charts.
    Best means most successful tickets per second among the *recorded* runs,
    not a statistically validated global optimum.
    """
    from backend.llm_usage_comparison.concurrency_benchmark import database_path

    path = database_path()
    if not path.is_file():
        return None, None
    columns = ("run_id", "provider", "model", "concurrency", "requests",
               "succeeded", "errors", "wall_s", "details_json")
    select = "SELECT " + ", ".join(columns) + " FROM operational_load_runs "
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                     uri=True, timeout=2)) as db:
            db.row_factory = sqlite3.Row
            latest = db.execute(select + "ORDER BY started_at DESC, rowid DESC LIMIT 1").fetchone()
            best = db.execute(
                select + "WHERE concurrency IN (2, 3) AND requests = succeeded "
                "AND errors = 0 AND requests > 0 AND wall_s > 0 "
                "ORDER BY (CAST(succeeded AS REAL) / wall_s) DESC, "
                "started_at DESC LIMIT 1"
            ).fetchone()
    except (OSError, sqlite3.Error):
        return None, None

    def convert(row):
        if row is None:
            return None
        result = dict(row)
        try:
            result["details"] = json.loads(result.pop("details_json"))
        except (ValueError, TypeError):
            result["details"] = []
        return result

    return convert(latest), convert(best)


def _model_key(model: dict) -> str:
    return model["provider"] + ":" + model["model"]


def _reset_sidebar() -> None:
    """Restore the measured V3 reference and the best saved parallel run.

    Never change live inference parameters, active priority or stored results.
    """
    base = load_baselines()
    defaults = _default_controls(base)
    _, best = _saved_parallel_runs()
    if best:
        from backend.llm_usage_comparison.simulator import available_models
        available = {_model_key(item) for item in available_models()}
        selected = best["provider"] + ":" + best["model"]
        if selected in available:
            defaults["concurrency"] = best["concurrency"]
            st.session_state["real-parallel-model"] = selected
            st.session_state["parallel-reset-notice"] = (
                f"Gespeicherten Bestwert geladen: {best['model']}, "
                f"{best['concurrency']} Tickets, {best['succeeded']}/{best['requests']} "
                f"erfolgreich, {best['wall_s']:.2f} s. "
                "Die Phase-3-Regler stehen auf der V3-Referenz."
            )
        else:
            st.session_state["parallel-reset-notice"] = (
                "Das bisher beste Testmodell ist derzeit nicht auswählbar; "
                "Phase 3 wurde auf die V3-Referenz zurückgesetzt."
            )
    else:
        st.session_state["parallel-reset-notice"] = (
            "Keine vollständig erfolgreiche Messung gespeichert; "
            "Phase 3 wurde auf die V3-Referenz zurückgesetzt."
        )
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
        st.caption("Zurücksetzen lädt die V3-Referenz und, falls vorhanden, "
                   "den besten vollständig erfolgreichen gespeicherten Paralleltest "
                   "nach Tickets pro Sekunde. Keine echte Modellkonfiguration wird geändert.")
        if st.session_state.get("parallel-reset-notice"):
            st.info(st.session_state["parallel-reset-notice"])
        st.caption("Berechnung: Vorschau aus den gemessenen V3-Referenzwerten")
        render_live_parallel_test(concurrency)
    return {"phase3": {"temperature": temperature, "max_tokens": max_tokens,
                        "retries": retries}, "concurrency": concurrency,
            "qwen_keep": qwen, "energy_active_w": energy_active_w}


def component_html(streamlit_theme: str = "auto", controls: dict | None = None) -> str:
    """Return a fully offline Plotly dashboard with the eight measured baselines.

    All controls update projected results in the iframe; they never contact an
    LLM provider, write files, or change actual inference settings.
    """
    base = load_baselines()
    # The V3 accuracy comes from actual stored 1,800-ticket CSVs when present.
    # HTTP load trials remain separate from batch-based scenario projections.
    evidence = verified_v3_models(base["models"])
    payload = {
        "models": evidence["models"], "weights": WEIGHTS,
        "evaluation_evidence": {
            "verified": evidence["verified_count"],
            "total": evidence["total_count"],
            "snapshot_disagreements": evidence["snapshot_disagreements"],
        },
        "http_measurements": saved_http_runs(),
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



def render_live_parallel_test(concurrency: int) -> None:
    """Actual two/three-ticket test: everything stays in the left sidebar."""
    from backend.llm_usage_comparison.concurrency_benchmark import TICKETS
    from backend.llm_usage_comparison.simulator import available_models
    from backend.llms.inference import definition
    from backend.llm_usage_comparison.parallel_test import run_live_parallel_test

    st.subheader("Echte Tests")
    with st.expander("Paralleltest · 2 oder 3 Tickets", expanded=False):
        st.caption(
            "Die Anzahl wird oben bei „Gleichzeitige Anfragen“ gewählt. "
            "Nur der Startknopf sendet reale Klassifikationsanfragen. "
            "Die Diagramme rechts bleiben Prognosen. "
            "Verwende ausschließlich fiktive Testtickets."
        )
        if concurrency == 1:
            st.info("Zuerst 2 oder 3 gleichzeitige Anfragen auswählen.")
        models = available_models()
        if not models:
            st.warning("Keine Modelle für einen neuen Test ausgewählt.")
        else:
            lookup = {_model_key(item): item for item in models}
            with st.form("real-parallel-classification"):
                selected = st.selectbox(
                    "Modell für den echten Test", list(lookup),
                    format_func=lambda key: (f"{lookup[key]['label']} · "
                                             f"{lookup[key]['provider'].title()}"),
                    key="real-parallel-model",
                )
                st.caption(
                    f"{concurrency} Tickets gleichzeitig. "
                    "Reale Tests verwenden die gespeicherten Inferenzparameter, "
                    "nicht die Phase-3-Prognoseregler. "
                    "Cloud-Anfragen können API-Kosten verursachen."
                )
                tickets = [
                    st.text_area(f"Testticket {slot + 1}", value=TICKETS[slot],
                                 height=85, max_chars=2000,
                                 key=f"real-parallel-ticket-{slot}")
                    for slot in range(concurrency if concurrency in (2, 3) else 2)
                ]
                submitted = st.form_submit_button(
                    f"{concurrency} Tickets gleichzeitig testen"
                    if concurrency in (2, 3) else "2 oder 3 auswählen",
                    type="primary", disabled=concurrency not in (2, 3),
                )
            if submitted:
                entry = lookup[selected]
                provider, model = entry["provider"], entry["model"]
                _, model_configuration = definition(provider, model)
                settings = model_configuration.get("inference", {}) if model_configuration else {}
                try:
                    with st.spinner("Echte parallele Klassifikationsanfragen laufen ..."):
                        result = run_live_parallel_test(
                            provider, model, tickets, settings=settings, timeout=30,
                        )
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error("Paralleltest konnte nicht vollständig erfasst werden: " + str(exc))
                else:
                    st.success(
                        f"Gespeichert: {result['succeeded']}/{result['requests']} "
                        f"erfolgreich · Observation-Lauf {result['run_id']}"
                    )
        latest, best = _saved_parallel_runs()
        if latest:
            st.markdown("**Letzter gespeicherter Test**")
            st.caption(
                f"{latest['model']} · {latest['concurrency']} Tickets · "
                f"{latest['succeeded']}/{latest['requests']} erfolgreich · "
                f"{latest['wall_s']:.2f} s Gesamtdauer"
            )
            for detail in latest["details"]:
                duration = detail.get("latency_s")
                seconds = f"{duration:.2f} s" if isinstance(duration, (int, float)) else "—"
                status = "Erfolgreich" if detail.get("success") else "Fehler"
                st.caption(f"Ticket {detail['ticket_slot'] + 1}: {status} · {seconds}")
            st.caption("Der vollständige Lauf ist in Observation gespeichert.")
        else:
            st.caption("Noch keine gespeicherten echten Paralleltests.")
        if best:
            st.markdown("**Bester gespeicherter Paralleltest**")
            st.caption(
                f"{best['model']} · {best['concurrency']} Tickets · "
                f"{best['succeeded']}/{best['requests']} erfolgreich · "
                f"{best['requests'] / best['wall_s']:.2f} Tickets/s "
                "(höchster gemessener Durchsatz vollständig erfolgreicher Läufe)."
            )
            st.caption("Nur Vergleich der bisherigen kleinen Stichprobe; "
                       "kein nachgewiesenes globales Optimum.")



def render():
    """Keep shared top navigation visible; display the original interactive app."""
    # LLM Configuration is a one-viewport dashboard: the native top navigation
    # stays visible, and only the left Streamlit sidebar scrolls. Streamlit's
    # default main content adds 128px above and 160px below the content, and
    # st.iframe(height=810) reserves its own 810px flex slot even if CSS shrinks
    # the actual iframe. Override both dimensions together to avoid blank space
    # and a second (main-page) scrollbar at any browser window height.
    st.html("""<style>
    :root { --phase-load-height: calc(100dvh - 72px); }
    [data-testid="stMain"] {
      overflow-y: hidden !important;
      overscroll-behavior-y: none;
    }
    [data-testid="stMainBlockContainer"] {
      box-sizing: border-box !important;
      height: 100dvh !important;
      max-height: 100dvh !important;
      min-height: 0 !important;
      padding: 64px 16px 8px !important;
      overflow: hidden !important;
    }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
      height: 100% !important;
      min-height: 0 !important;
      gap: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
      flex: 0 0 var(--phase-load-height) !important;
      height: var(--phase-load-height) !important;
      min-height: 0 !important;
    }
    iframe[data-testid="stIFrame"] {
      display: block !important;
      height: var(--phase-load-height) !important;
      min-height: 0 !important;
    }
    [data-testid="stSidebarContent"] {
      overflow-y: auto !important;
      overscroll-behavior-y: contain;
    }
    </style>""")
    st.set_page_config(page_title="LLM Configuration", layout="wide",
                       initial_sidebar_state="expanded")
    base = load_baselines()
    controls = sidebar_controls(base)
    selected = st.context.theme.get("type") or "auto"
    st.iframe(component_html(selected, controls), height=810)


if __name__ == "__main__":
    render()
