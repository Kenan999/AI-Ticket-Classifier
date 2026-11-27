"""One source-backed visualization for LLM input/output comparison.

Never show hypothetical accuracy, invented latency or future-phase measurements.
The model lab is driven exclusively by recorded, matching functional I/O checks.
"""
import altair as alt
import pandas as pd
import streamlit as st

from backend.llm_usage_comparison.evidence import (
    PHASES, SCENARIOS, SOURCES, display_cells, load_evidence, summarize, winners,
)
from backend.llm_usage_comparison.simulator import available_models
from backend.llm_usage_comparison.historical_evaluations import load_runs


COLORS = {
    "Best cloud": "#176CBB",
    "Best local": "#14795C",
    "Measured": "#345E83",
    "Partial": "#B17D37",
    "Not tested": "#485369",
    "Incomplete": "#79618B",
    "Unmeasured": "#343E50",
}


def _diagram(rows, models, phases):
    """A scatter-style status diagram: eight LLMs across three phases.

    Phase 2 and Phase 3 have no verified measurements. Their points are muted
    placeholders, never invented performance scores.
    """
    frame = pd.DataFrame(rows)
    if frame.empty:
        return None
    order = [model["label"] for model in models]
    frame["Dot status"] = frame.apply(
        lambda row: (
            "Unmeasured" if row["Phase"] != "Phase 1"
            else "Measured" if pd.notna(row["Passed"])
            else row["Status"]
        ), axis=1,
    )
    frame["Dot size"] = frame["Dot status"].map(
        {"Measured": 1, "Incomplete": .65, "Not tested": .45,
         "Unmeasured": .30}).fillna(.4)
    frame["Description"] = frame.apply(
        lambda row: (f'{row["Passed"]}/{row["Total"]} functional checks · '
                     f'{row["Time (s)"]:.2f} s'
                     if row["Dot status"] == "Measured"
                     else "No verified measurements for this model and phase"),
        axis=1,
    )
    labels = {
        "Phase 1": "1 · RECORDED FUNCTIONAL CHECKS",
        "Phase 2": "2 · AFTER LLM CHANGES",
        "Phase 3": "3 · DEPLOYED TICKETS",
    }
    frame["Phase label"] = frame["Phase"].map(labels)
    chart = alt.Chart(frame).mark_circle(
        stroke="#b9d8ed", strokeWidth=1.2, opacity=.94
    ).encode(
        x=alt.X("Phase label:N", sort=[labels[p] for p in phases],
                title=None, axis=alt.Axis(labelAngle=0, labelFontSize=11)),
        y=alt.Y("Model:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=245, labelFontSize=12)),
        color=alt.Color(
            "Dot status:N", title="Evidence",
            scale=alt.Scale(
                domain=["Measured", "Incomplete", "Not tested", "Unmeasured"],
                range=["#13d99a", "#f0c23d", "#469dd5", "#60738b"],
            ),
        ),
        size=alt.Size("Dot size:Q", scale=alt.Scale(domain=[.3, 1],
                      range=[145, 640]), legend=None),
        tooltip=[
            alt.Tooltip("Model:N"), alt.Tooltip("Provider:N"),
            alt.Tooltip("Phase:N"), alt.Tooltip("Dot status:N", title="Evidence"),
            alt.Tooltip("Description:N", title="Observed result"),
            alt.Tooltip("Detail:N"),
        ],
    ).properties(height=max(440, len(order) * 58))
    return chart.configure_view(stroke=None, fill="#091726").configure_axis(
        labelColor="#d4e6f2", titleColor="#d4e6f2",
        gridColor="#23344b", domainColor="#456075", tickColor="#456075",
    ).configure_legend(labelColor="#d4e6f2", titleColor="#d4e6f2")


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
    """Every original run is shown by default, with no new provider requests."""
    runs, issues = load_runs(models=models)
    st.subheader("Historical classification evaluations")
    st.caption(
        "Archived measured results · Smoke (45), Validation (180), "
        "Final (1,800) · V1, V2, V3. These are dataset test modes, "
        "**not** development Phases 1–3 or live deployment results."
    )
    if issues:
        st.warning(f"{len(issues)} historical files failed validation and were excluded.")
        with st.expander("Historical import issues"):
            st.code("\\n".join(issues))
    if not runs:
        st.info(
            "No verified historical CSVs are available in the local results "
            "archive. The development phase diagram above remains visible."
        )
        return
    st.caption(
        f"**{len(runs)} verified runs** across "
        f"**{len({row['model'] for row in runs})} models** · "
        f"**{sum(row['tickets'] for row in runs):,} ticket predictions** "
        "(the same dataset tickets are reused across models and prompts)."
    )
    st.altair_chart(
        _history_scatter(runs, models), width="stretch",
        key="llm-historical-accuracy-scatter",
    )
    with st.expander("All recorded evaluation results", expanded=False):
        table = pd.DataFrame(runs)
        table["Accuracy (%)"] = table["accuracy_pct"].round(2)
        table["Macro-F1"] = table["macro_f1"].round(3)
        table = table.rename(columns={
            "label": "Model", "mode": "Dataset", "prompt": "Prompt",
            "correct": "Correct", "tickets": "Tickets",
            "errors": "Provider errors", "source": "Source file",
        })
        st.dataframe(
            table[["Model", "Dataset", "Prompt", "Accuracy (%)",
                   "Macro-F1", "Correct", "Tickets", "Provider errors",
                   "Source file"]],
            hide_index=True, width="stretch",
        )
    st.caption(
        "Source: local, Git-ignored "
        "results/llm_configuration_results/historical_evaluations/. "
        "Missing or invalid runs are never imputed. This comparison "
        "does not alter the active models or the V3 classification default."
    )


def _winner_card(label, rows, scenario):
    if not rows:
        st.metric(label, "Not established", "Comparable checks unavailable",
                  delta_color="off")
        return
    names = ", ".join(row["label"] for row in rows)
    sample = rows[0]
    suffix = f"{sample['passed']}/{sample['total']} checks • {sample['seconds']:.2f} s"
    st.metric(label, names, suffix, delta_color="off")
    st.caption("Measured checks, not calibrated answer quality or general accuracy")


def render():
    st.html("""<style>
    .llm-one-diagram {border-radius:18px;padding:20px 24px;
       background:linear-gradient(120deg,#102C4D,#15547A);color:#F2F8FF;
       margin-bottom:1.1rem;}
    .llm-one-diagram h2 {font-size:1.85rem;margin:0 0 8px;color:#F8FAFC;}
    .llm-one-diagram p {margin:0;line-height:1.5;color:#D4E8F8;}
    [data-testid="stMetric"] {border-radius:14px;
       border:1px solid rgba(125,145,180,.25);padding:12px 16px;}
    </style>""")
    # This historical analysis intentionally displays the entire registry.
    # Classification, Evaluation job creation, Observation and Configuration
    # keep the three currently selected operational models separately.
    models = available_models(include_archived=True)
    with st.sidebar:
        st.header("Input / output tests")
        source = st.selectbox("Recorded test run", list(SOURCES), key="llm-evidence-run")
        scenario = st.selectbox(
            "Test scenario", list(SCENARIOS), key="llm-evidence-scenario",
            format_func=lambda value: (
                "8 test cases (not 8 LLMs)" if value == "All 8 input/output checks"
                else value
            ),
        )
        st.caption("Changing the test or run recalculates both winners from the saved measurements.")
        st.markdown("**Inference settings**")
        st.caption(
            "Temperature, top-p, top-k and min-p changes require real "
            "paired model runs. Saved functional tests have no measured "
            "before/after scores for those adjustments, so this page does "
            "not invent their effects."
        )
    st.html("""<section class="llm-one-diagram">
      <h2>LLM Configuration Results</h2>
      <p>Eight previously tested local and cloud models across all three
      development phases. Filled dots show recorded functional checks;
      muted dots mark phases without measurements. Historical classification
      accuracy appears in a second scatter plot below.</p>
    </section>""")
    model_names = " · ".join(model["label"] for model in models)
    st.caption(
        f"**{len(models)} historical LLMs:** {model_names}. "
        "This historical dashboard includes archived models without enabling "
        "them for new classification or changing the active provider shortlist."
    )
    try:
        report = load_evidence(source)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Recorded model test report is unavailable or invalid ({type(exc).__name__}).")
        return
    rows = summarize(models, report, scenario)
    best = winners(rows)
    a, b = st.columns(2)
    with a:
        _winner_card("Best cloud LLM · selected scenario", best["cloud"], scenario)
    with b:
        _winner_card("Best local LLM · selected scenario", best["local"], scenario)
    st.caption(
        f"Evidence: {source}. Ranking = most passed matching functional "
        "checks, then least total recorded time. Each test is one observed "
        "input/output check; pass rate is NOT customer-ticket accuracy."
    )

    selected_phases = st.multiselect(
        "Phases visible in the one diagram",
        list(PHASES), default=list(PHASES),
        key="llm-visible-phases",
        help="Uncheck Phase 2, Phase 3, or both. Rankings always remain visible above.",
    )
    if not selected_phases:
        st.info("Select at least one phase to display the diagram.")
    else:
        frame = display_cells(rows, selected_phases, picked_winners=best)
        chart = _diagram(frame, models, selected_phases)
        st.altair_chart(chart, width="stretch", key="llm-single-comparison-diagram")

    _historical_results(models)

    st.caption(
        "**Phase 1:** actual saved end-to-end functional tests, before "
        "any LLM-level optimization in this feature. **Phase 2:** no verified "
        "runs after inference adjustment or fine-tuning yet. **Phase 3:** "
        "no verified deployment comparison of updated models yet. "
        "Empty cells are not failures."
    )
    with st.expander("Measurements and selection method"):
        st.write(
            "The diagram displays the currently selected models. "
            "Historical runs still retain results for previously tested models. "
            "For any selected scenario, both winners "
            "are recomputed independently using only complete identical check "
            "sets. A tie on both passed checks and elapsed time remains a tie."
        )
        st.write(
            "Measured elapsed seconds are the sum of the selected test checks. "
            "These are not isolated model-token generation times, not "
            "single-request p95 latencies, and not a guarantee of correctness. "
            "Classification is only one scenario beside conversation routing "
            "and customer reply generation."
        )
        st.write(
            "Saved report: " + str(SOURCES[source].relative_to(
                SOURCES[source].parents[2]))
        )
        st.write(
            "This display does not read or rewrite training results, "
            "inference configurations, prompts, live tickets, or model weights."
        )


if __name__ == "__main__":
    render()
