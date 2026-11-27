"""Source-backed model comparison and explicit inference controls.

The historical chart and measured speed remain immutable. Settings change
only on an explicit Save click, using the existing per-model validation.
Active model selection and default classification prompt remain untouched.
"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from backend.llm_usage_comparison.simulator import available_models
from backend.llm_usage_comparison.historical_evaluations import load_runs
from backend.llm_usage_comparison.performance import performance_rows
from backend.llm_usage_comparison.evidence import load_evidence, summarize
from backend.llms.inference import SPECS, capabilities, definition, save


def _history_scatter(records, models):
    """Measured dataset classification accuracy; 3 tests, 3 prompts, 8 LLMs."""
    frame = pd.DataFrame(records)
    if frame.empty:
        return None
    labels = [model["label"] for model in models]
    frame["Dataset"] = frame["mode"].map({
        "smoke": "Smoke · 45", "validation": "Validation · 180",
        "final": "Final · 1,800",
    })
    palette = ["#19db9d", "#40bddd", "#ffcf4c", "#a8f26a",
               "#bf9df6", "#ff8e68", "#4a95eb", "#ffacdc"]
    chart = alt.Chart(frame).mark_circle(
        size=150, stroke="#061422", strokeWidth=1.2, opacity=.90
    ).encode(
        x=alt.X("accuracy_pct:Q", scale=alt.Scale(domain=[0, 100]),
                title="Classification accuracy (%)",
                axis=alt.Axis(format=".0f", tickCount=6)),
        y=alt.Y("label:N", sort=labels, title=None,
                axis=alt.Axis(labelLimit=235, labelFontSize=11)),
        yOffset=alt.YOffset("prompt:N", sort=["V1", "V2", "V3"]),
        color=alt.Color(
            "label:N", scale=alt.Scale(domain=labels, range=palette),
            legend=None,
        ),
        shape=alt.Shape("prompt:N", title="Prompt"),
        tooltip=[
            alt.Tooltip("label:N", title="Model"),
            alt.Tooltip("provider:N", title="Provider"),
            alt.Tooltip("Dataset:N"), alt.Tooltip("prompt:N", title="Prompt"),
            alt.Tooltip("accuracy_pct:Q", title="Accuracy (%)", format=".2f"),
            alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f"),
            alt.Tooltip("correct:Q", title="Correct"),
            alt.Tooltip("tickets:Q", title="Tickets"),
            alt.Tooltip("errors:Q", title="Provider errors"),
            alt.Tooltip("source:N", title="Original CSV"),
        ],
    ).properties(width=320, height=max(410, len(labels) * 54))
    return chart.facet(
        column=alt.Column("Dataset:N",
            sort=["Smoke · 45", "Validation · 180", "Final · 1,800"],
            header=alt.Header(title=None, labelFontSize=13)),
    ).resolve_scale(y="shared").configure_view(
        stroke=None, fill="#091726",
    ).configure_axis(
        labelColor="#d4e6f2", titleColor="#d4e6f2",
        gridColor="#263c52", domainColor="#456075", tickColor="#456075",
    ).configure_header(labelColor="#d4e6f2").configure_legend(
        labelColor="#d4e6f2", titleColor="#d4e6f2",
    )


def _historical_results(models):
    """Keep the saved scatter plot, but do not show a raw run-record table."""
    runs, issues = load_runs(models=models)
    st.subheader("Historical classification performance")
    st.caption(
        "Measured classification accuracy · Smoke (45), Validation (180), "
        "Final (1,800) · Prompt V1, V2 and V3. These are dataset "
        "comparisons, not effects of tuning controls."
    )
    if issues:
        st.warning(f"{len(issues)} invalid historical files were excluded.")
    if runs:
        st.altair_chart(
            _history_scatter(runs, models), width="stretch",
            key="llm-historical-accuracy-scatter",
        )
        st.caption(
            f"{len(runs)} verified historical runs · "
            f"{len({run['model'] for run in runs})} models. "
            "Original CSVs are preserved locally; no evaluations were rerun."
        )
    else:
        st.info("No verified historical classification measurements found.")
    return runs


def _performance_criteria(models, runs):
    """Use independent source-backed measurements for meaningful sliders."""
    st.subheader("Performance criteria")
    st.caption(
        "Compare measured classification accuracy and Macro-F1 with the "
        "separate recorded **8-check functional suite duration**. "
        "That duration is not per-ticket inference latency, p95, or a speed "
        "prediction under new parameter values."
    )
    first, second, third, fourth = st.columns([1.15, 1.15, 1.5, 1.6])
    mode = first.selectbox(
        "Dataset", ["smoke", "validation", "final"], index=2,
        format_func=lambda x: {
            "smoke": "Smoke · 45", "validation": "Validation · 180",
            "final": "Final · 1,800",
        }[x],
        key="llm-criteria-dataset",
    )
    prompt = second.selectbox(
        "Measured prompt", ["V1", "V2", "V3"], index=2,
        key="llm-criteria-prompt",
    )
    min_accuracy = third.slider(
        "Minimum accuracy (%)", min_value=0, max_value=100, value=90,
        step=1, key="llm-min-accuracy",
    )
    max_suite_seconds = fourth.slider(
        "Max recorded suite time (s)", min_value=1, max_value=120,
        value=40, step=1, key="llm-max-suite-time",
    )
    try:
        # These functional tests are a different benchmark from the dataset
        # CSVs. Do not attach their timings to a particular prompt version.
        suite = summarize(models, load_evidence("Latest recheck"))
        timing_available = True
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        suite = []
        timing_available = False
    rows = performance_rows(
        models, runs, suite, mode=mode, prompt=prompt,
        min_accuracy=min_accuracy, max_suite_seconds=max_suite_seconds,
    )
    matched = [row for row in rows if row["Criteria"] == "Meets both criteria"]
    accuracy_matches = [
        row for row in rows if row["Accuracy (%)"] is not None
        and row["Accuracy (%)"] >= min_accuracy
    ]
    timings = [row for row in rows if row["8-check suite (s)"] is not None]
    c1, c2, c3 = st.columns(3)
    c1.metric("At or above accuracy target", f"{len(accuracy_matches)} / {len(models)}")
    c2.metric("With comparable suite timing", f"{len(timings)} / {len(models)}")
    c3.metric("Meeting both thresholds", f"{len(matched)} / {len(models)}")
    if not timing_available:
        st.info("Recorded functional suite timing is unavailable in this checkout.")
    st.caption(
        "An unavailable timing is **unknown**, not a failed or zero-second "
        "measurement. Threshold sliders filter recorded evidence only."
    )
    frame = pd.DataFrame(rows)
    # Missing source measurements are nullable, never zero: convert mixed
    # None/float columns before numeric formatting.
    for column, digits in (("Accuracy (%)", 2),
                           ("Macro-F1", 3),
                           ("8-check suite (s)", 2)):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").round(digits)
    st.dataframe(
        frame[["Model", "Provider", "Accuracy (%)", "Macro-F1",
               "Correct / tickets", "8-check suite (s)", "Checks passed",
               "Criteria"]],
        hide_index=True, width="stretch",
    )


def _initial_value(parameter, config):
    """UI draft starting values; not inferred measured or API defaults."""
    current = config.get("inference", {})
    if parameter in current:
        return current[parameter]
    if parameter == "temperature":
        return config.get("runtime", {}).get("default_temperature", 0.0)
    if parameter == "max_output_tokens":
        return config.get("runtime", {}).get("default_max_tokens", 512)
    return {
        "top_p": 1.0, "top_k": 0, "min_p": 0.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0,
        "repetition_penalty": 1.0, "seed": 0, "stop": [],
    }[parameter]


def _model_parameters(models):
    """All changeable controls for the selected LLM, via existing validation."""
    st.subheader("Model inference parameters")
    st.caption(
        "Select any historical cloud or local model to inspect its **supported** "
        "parameters. Sliders are drafts until you press Save. They never "
        "recalculate previous accuracy or timing measurements."
    )
    default_index = next(
        (i for i, model in enumerate(models)
         if model["provider"] == "local" and model["key"] == "qwen3"),
        0,
    )
    option = st.selectbox(
        "LLM to configure",
        range(len(models)), index=default_index,
        format_func=lambda index: (
            f'{models[index]["provider"].title()} · {models[index]["label"]}'
        ),
        key="llm-parameter-model",
    )
    model = models[option]
    provider, name = model["provider"], model["model"]
    _, config = definition(provider, name)
    if config is None:
        st.warning("Configuration is not registered for this model.")
        return
    allowed = capabilities(provider, name)
    supported = [key for key in SPECS if allowed.get(key) == "supported"]
    unavailable = [key for key in SPECS if allowed.get(key) != "supported"]
    st.caption(f'Configurable: {", ".join(supported)}.')
    if unavailable:
        st.caption("Not exposed for this model (unsupported or unverified): "
                   + ", ".join(unavailable) + ".")
    prefix = "llm-parameter-" + provider + "-" + config["id"]
    current = config.get("inference", {})
    with st.form("form-" + prefix):
        changes = {}
        columns = st.columns(2)
        for index, parameter in enumerate(supported):
            col = columns[index % 2]
            kind, minimum, maximum = SPECS[parameter]
            if parameter == "max_output_tokens" and provider == "local":
                maximum = config["runtime"]["max_output_tokens"]
            with col:
                enabled = st.checkbox(
                    "Override " + parameter,
                    value=parameter in current,
                    key=prefix + "-" + parameter + "-enabled",
                )
                value = _initial_value(parameter, config)
                if parameter == "stop":
                    raw = st.text_input(
                        "stop (JSON list, up to 4 unique strings)",
                        value=json.dumps(value),
                        key=prefix + "-stop",
                    )
                    value = raw
                elif parameter == "seed":
                    value = st.number_input(
                        parameter, min_value=int(minimum),
                        max_value=int(maximum), value=int(value),
                        step=1, key=prefix + "-" + parameter,
                    )
                else:
                    value = st.slider(
                        parameter, min_value=kind(minimum),
                        max_value=kind(maximum), value=kind(value),
                        step=1 if kind is int else .05,
                        key=prefix + "-" + parameter,
                    )
                if enabled:
                    changes[parameter] = value
        submitted = st.form_submit_button(
            "Save selected model overrides",
            help="Writes only the selected model's saved inference overrides.",
        )
    if submitted:
        try:
            if "stop" in changes:
                changes["stop"] = json.loads(changes["stop"])
            # The existing backend validates supported parameters and ranges.
            save(provider, name, changes)
        except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
            st.error("Settings not saved: " + str(exc))
        else:
            st.success(
                f"Overrides saved for {model['label']}. Historical metrics "
                "remain unchanged; rerun tests to evaluate any new behavior."
            )
    st.caption(
        "These saved overrides can affect subsequent calls using this exact "
        "model, including classification and evaluation. Selecting a model "
        "here does not change the active provider list or Prompt V3 default. "
        "An unchecked override keeps that task's existing defaults."
    )


def render():
    # This historical analysis intentionally displays the entire registry.
    # Classification, Evaluation job creation, Observation and Configuration
    # continue using their separate active-model shortlist.
    models = available_models(include_archived=True)
    st.title("LLM Configuration Results")
    st.caption(
        "Measured historical model comparisons with adjustable performance "
        "criteria and explicit cloud/local inference controls below. "
        "Only real recorded measurements appear in the chart."
    )
    runs = _historical_results(models)
    _performance_criteria(models, runs)
    _model_parameters(models)


if __name__ == "__main__":
    render()
