"""LLM Configuration page: model details, parameter editing, and the three-phase comparison.

Only recorded end-to-end functional checks can have measured percentages.
Phase 3 is the current measured suite. Phase 1 and Phase 2 stay unmeasured until comparable runs exist.
Existing inference controls and optional concurrency checks are separate.
"""
import hashlib
import json

import altair as alt
import pandas as pd
import streamlit as st

from backend.llm_usage_comparison.configuration_history import read_changes
from backend.llm_usage_comparison.concurrency_benchmark import (
    latest_results, readiness, run_benchmark, save_benchmark, fingerprint,
)
from backend.llm_usage_comparison.parameter_view import (
    allowed_range, starting_value, supported_parameters,
)
from backend.llm_usage_comparison.simulator import available_models
from backend.llm_usage_comparison.evidence import (
    PHASES, SCENARIOS, load_evidence, summarize, display_cells, winners,
)
from backend.llms.inference import SPECS, definition, save


def _model_labels(models):
    return [model["provider"].title() + " · " + model["label"]
            for model in models]


def _phase_diagram(records, models, phases):
    """One 8-model x selected-phases plot of recorded functional pass rates.

    An unmeasured phase shows a dash, never an invented or zero-percent value.
    Unlike a numeric performance plot, the phase axis is categorical.
    """
    model_order = [model["label"] for model in models]
    if not phases:
        return None
    rows = []
    for item in records:
        measured = item["Pass rate"] is not None
        rows.append({
            "Model": item["Model"],
            "Phase": item["Phase"],
            "Percent": round(float(item["Pass rate"]) * 100, 2)
                       if measured else None,
            "Visible": (f'{item["Pass rate"]:.0%}' if measured else "—"),
            "Evidence": "Gemessen" if measured else "Nicht gemessen",
            "Detail": item["Detail"],
            "Checks": item["Result"],
        })
    frame = pd.DataFrame(rows)
    x = alt.X(
        "Phase:N", sort=phases, title=None,
        scale=alt.Scale(domain=phases),
        axis=alt.Axis(
            labelColor="#d4e6f2", titleColor="#d4e6f2", labelAngle=0,
            labelFontSize=13, ticks=False, domainColor="#456075",
        ),
    )
    y = alt.Y(
        "Model:N", sort=model_order, title=None,
        scale=alt.Scale(domain=model_order),
        axis=alt.Axis(
            labelLimit=250, labelColor="#d5ecf7", labelFontSize=12,
            labelPadding=8, ticks=False, domainColor="#456075",
        ),
    )
    shared = alt.Chart(frame).encode(
        x=x, y=y,
        tooltip=[
            alt.Tooltip("Model:N", title="Modell"),
            alt.Tooltip("Phase:N", title="Phase"),
            alt.Tooltip("Evidence:N", title="Nachweis"),
            alt.Tooltip("Percent:Q", title="Funktionstests bestanden (%)", format=".1f"),
            alt.Tooltip("Checks:N", title="Testumfang / Laufzeit"),
            alt.Tooltip("Detail:N", title="Beschreibung"),
        ],
    )
    circles = shared.mark_circle(size=1850, strokeWidth=1.5).encode(
        color=alt.Color(
            "Evidence:N", sort=["Gemessen", "Nicht gemessen"],
            scale=alt.Scale(
                domain=["Gemessen", "Nicht gemessen"],
                range=["#16b995", "#3d5268"],
            ),
            legend=alt.Legend(
                title="Datenstatus", orient="bottom",
                labelColor="#d4e6f2", titleColor="#d4e6f2",
            ),
        ),
        stroke=alt.Stroke(
            "Evidence:N",
            scale=alt.Scale(
                domain=["Gemessen", "Nicht gemessen"],
                range=["#b0f8e5", "#768da2"],
            ),
            legend=None,
        ),
    )
    text = shared.mark_text(
        fontSize=13, color="#fff", fontWeight="bold",
        align="center", baseline="middle",
    ).encode(text=alt.Text("Visible:N"))
    return alt.layer(circles, text).properties(
        height=max(420, len(model_order) * 60),
        background="#091726",
    ).configure_view(
        stroke=None, fill="#091726",
    ).configure_axis(gridColor="#263c52")


def _base_for(model, current):
    version = hashlib.sha256(
        json.dumps(current, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    return ("operational-" + model["provider"] + "-"
            + model["key"].replace("/", "_") + "-" + version)



def _configuration_details(model, config):
    """Unique Configuration-page details, driven by the shared model picker."""
    from backend.evaluation import evaluate as evaluation
    from backend.llms import local_catalog
    from backend.llms.inference import capabilities
    from backend.llms.registry import active_model_configuration

    provider, name = model["provider"], model["model"]
    environment = evaluation.load_env()
    st.caption(provider.title() + " · " + name)
    providers = {
        item["id"]: item
        for item in active_model_configuration(environment)["llms"]
    }
    entry = providers.get(provider)
    if entry is not None and entry.get("model") not in {
        item["model"] for item in entry["models"]
    }:
        st.warning(
            f"Active environment model {entry['model']} is not registered. "
            "Parameter support is unknown; these overrides do not apply to it."
        )
    if provider == "local":
        catalog = local_catalog.listing(active_only=False)
        active = next(
            item for item in catalog["models"] if item["id"] == catalog["selected"]
        )
        installed = next(
            (item["installed"] for item in catalog["models"]
             if item["id"] == model["key"]),
            False,
        )
        st.info(f"Current local model: {active['label']}")
        st.caption(
            "Only one local model is loaded at a time. Evaluation selects its "
            "own model for each run. Selecting a model here for inspection "
            "does not switch the active model."
        )
        if st.button(
            "Use this local model",
            disabled=not installed,
            key="config-use-local-" + model["key"],
        ):
            try:
                local_catalog.select(model["key"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()
        if not installed:
            st.caption(
                "Download incomplete. Configuration can be inspected and saved "
                "before inference is available."
            )
        runtime = config.get("runtime") or {}
        if "context_budget_tokens" in runtime and "max_output_tokens" in runtime:
            st.caption(
                f"Local runtime: {runtime['context_budget_tokens']} combined "
                f"prompt/output tokens; {runtime['max_output_tokens']} maximum "
                "output tokens."
            )
    else:
        configured = bool(
            environment.get(provider.upper() + "_API_KEY", "").strip()
        )
        st.caption(
            "API key configured. Availability is checked when a request is sent."
            if configured else
            "API key is missing from the local configuration."
        )
    st.caption(
        "Saved overrides apply to new classification, routing, evaluation and "
        "chat requests for this exact model. Sampling filters have no effect "
        "at temperature 0."
    )
    statuses = capabilities(provider, name)
    st.dataframe(
        [{"Parameter": key, "Support": value} for key, value in statuses.items()],
        hide_index=True, width="stretch",
    )


def _editor(models):
    idx = next((i for i, m in enumerate(models)
                if m["provider"] == "local" and m["key"] == "qwen3"), 0)
    left, right = st.columns([1.0, 3.05], gap="medium")
    with left:
        index = st.selectbox(
            "Model to tune and test", options=list(range(len(models))),
            index=idx, format_func=lambda i: _model_labels(models)[i],
            key="operational-model",
        )
        model = models[index]
        provider, name = model["provider"], model["model"]
        _, config = definition(provider, name)
        if config is None:
            st.error("Unregistered model")
            return
        _configuration_details(model, config)
        supported = supported_parameters(provider, name)
        saved = dict(config.get("inference", {}))
        prefix = _base_for(model, saved)
        st.caption("LIVE PREVIEW · sliders do not send requests")
        draft = {}
        valid_stop = True
        col_a, col_b = st.columns(2, gap="small")
        names = {
            "max_output_tokens": "Output tokens",
            "top_p": "Top-p", "top_k": "Top-k",
            "min_p": "Min-p",
            "presence_penalty": "Presence penalty",
            "frequency_penalty": "Frequency penalty",
            "repetition_penalty": "Repetition penalty",
        }
        for i, parameter in enumerate(supported):
            kind, _low, _high = SPECS[parameter]
            lo, hi = allowed_range(parameter, provider, config)
            val = starting_value(parameter, config)
            with (col_a if i % 2 == 0 else col_b):
                key = prefix + "-" + parameter
                if parameter == "stop":
                    raw = st.text_input(
                        "Stop strings (JSON)", value=json.dumps(val),
                        key=key, help="Up to four stop sequences",
                    )
                    try:
                        parsed = json.loads(raw)
                        valid_stop = valid_stop and isinstance(parsed, list)
                        draft[parameter] = parsed if isinstance(parsed, list) else val
                    except (TypeError, ValueError):
                        valid_stop = False
                        draft[parameter] = val
                elif parameter == "seed":
                    draft[parameter] = st.number_input(
                        "Seed", min_value=int(lo), max_value=int(hi),
                        value=int(val), step=1, key=key,
                    )
                else:
                    draft[parameter] = st.slider(
                        names.get(parameter, "Temperature"),
                        min_value=kind(lo), max_value=kind(hi),
                        value=kind(val),
                        step=1 if kind is int else .05,
                        key=key,
                    )
        # Unchanged call-site defaults remain omitted, so a slider preview
        # doesn't silently enable unknown provider defaults.
        overrides = {
            key: value for key, value in draft.items()
            if key in saved or value != starting_value(key, config)
        }
        from backend.llms.inference import validate
        try:
            validate(provider, name, overrides)
        except (TypeError, ValueError) as exc:
            valid_stop = False
            st.caption("Invalid setting: " + str(exc))
        ready = readiness(provider, name)
        with st.container():
            st.caption(
                f"{len(supported)} supported controls · "
                f"{len(saved)} saved overrides · "
                f"{sum(draft[k] != saved.get(k, starting_value(k, config)) for k in draft)} "
                "changes in preview"
            )
            c1, c2 = st.columns(2, gap="small")
            save_pressed = c1.button(
                "Save", type="primary", use_container_width=True,
                disabled=not valid_stop or overrides == saved,
                key=prefix + "-save",
            )
            reset_pressed = c2.button(
                "Discard", use_container_width=True,
                disabled=overrides == saved, key=prefix + "-discard",
            )
            run_pressed = st.button(
                "Run load check · 1 / 2 / 3 requests",
                use_container_width=True,
                disabled=not valid_stop or bool(ready),
                key=prefix + "-run-load",
            )
            if ready:
                st.caption("Live check unavailable: " + ready)
        if save_pressed:
            try:
                save(provider, name, overrides)
            except (OSError, ValueError, TypeError) as exc:
                st.error("Save failed: " + str(exc))
            else:
                st.success("Settings saved for this model.")
                st.rerun()
        if reset_pressed:
            for param in supported:
                st.session_state.pop(prefix + "-" + param, None)
            st.rerun()
        if run_pressed:
            with st.spinner("Running independent live 1/2/3-request checks"):
                try:
                    result = run_benchmark(provider, name, overrides)
                    save_benchmark(result)
                except (OSError, ValueError, TypeError) as exc:
                    st.error("Check could not complete: " + str(exc))
                else:
                    st.rerun()
    with right:
        st.markdown(
            '<div class="ops-chart-heading">LLM-Vergleich über drei Phasen'
            '<span>8 Modelle · eine Grafik · belegte Prozentwerte</span></div>',
            unsafe_allow_html=True,
        )
        selected_scenario = st.selectbox(
            "Vergleichbare Prüffragen", list(SCENARIOS),
            key="llm-phase-check-set",
            format_func=lambda value: (
                "Alle 8 Funktionstests"
                if value == "All 8 input/output checks" else value
            ),
        )
        phases = st.multiselect(
            "Phasen im Diagramm",
            list(PHASES), default=list(PHASES),
            key="llm-phase-visibility",
            help="Phase 1, 2 und 3 einzeln ein- oder ausblenden.",
        )
        st.caption(
            "Phase 3: aktuelle gespeicherte Funktionstests. "
            "Phase 1 und Phase 2: keine vergleichbaren gemessenen Läufe vorhanden. "
            "Ein Strich bedeutet: kein entsprechender Messwert vorhanden."
        )
        try:
            record = load_evidence()
            rows = summarize(models, record, selected_scenario)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            st.error(
                "Die gesicherten Funktionstests können nicht geladen werden "
                f"({type(exc).__name__}). Keine Messwerte werden ergänzt."
            )
            rows = None

        if rows is not None:
            if not phases:
                st.info("Wähle mindestens eine Phase für das Diagramm.")
            else:
                frame = display_cells(rows, phases, picked_winners=winners(rows))
                chart = _phase_diagram(frame, models, phases)
                st.altair_chart(
                    chart, width="stretch", theme=None,
                    key="llm-single-three-phase-diagram",
                )
            count = sum(row["ratio"] is not None for row in rows)
            st.caption(
                f"Phase 3: {count}/{len(models)} Modelle mit vollständigen "
                "Funktionsmessungen. Prozentwerte sind Anteile bestandener "
                "Prüffragen, **nicht** Accuracy auf dem Ticketdatensatz. "
                "Ein Strich bedeutet: kein entsprechender Messwert vorhanden."
            )
        st.caption(
            "Die Parameter links sind nur ein Konfigurationsentwurf. "
            "Ohne neue, vergleichbare Tests verändern Regler keine "
            "gemessenen Prozentwerte. Der separate 1/2/3-Anfragen-Lasttest "
            "ist nicht mit den Entwicklungsphasen zu verwechseln."
        )


def render():
    """Clean slate: only the left-sidebar phase sliders. Main area stays empty.

    The existing editor, phase diagram and projection charts stay in this module
    and in phase_projection_charts.py, but are not drawn until they are wired back.
    Hard-coded colours are omitted so Streamlit's native light/dark theme applies.
    """
    # Chrome hiding is injected in the sidebar so the main area has no widgets.
    # The hamburger menu is kept: in Streamlit 1.67 the native System/Light/Dark
    # toggle lives inside it (data-testid=stThemeSwitcher). Hiding stMainMenu
    # would remove the only built-in theme switcher.
    from backend.ui.phase_projection_charts import render_sidebar
    render_sidebar()


if __name__ == "__main__":
    render()
