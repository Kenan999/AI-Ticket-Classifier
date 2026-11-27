"""One source-backed historical LLM classification scatter plot.

Only measured historical results are displayed; no phase placeholders or
simulated performance. This page never changes active model selection.
"""
import altair as alt
import pandas as pd
import streamlit as st

from backend.llm_usage_comparison.simulator import available_models
from backend.llm_usage_comparison.historical_evaluations import load_runs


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
        "**not** post-training or live deployment results."
    )
    if issues:
        st.warning(f"{len(issues)} historical files failed validation and were excluded.")
        with st.expander("Historical import issues"):
            st.code("\\n".join(issues))
    if not runs:
        st.info(
            "No verified historical CSVs are available in the local results "
            "archive. No data is invented for missing runs."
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


def render():
    # This historical analysis intentionally displays the entire registry.
    # Classification, Evaluation job creation, Observation and Configuration
    # continue using their separate active-model shortlist.
    models = available_models(include_archived=True)
    st.title("LLM Configuration Results")
    st.caption(
        "One scatter plot for all eight historical LLMs, with their measured "
        "classification accuracy from Smoke (45), Validation (180), and "
        "Final (1,800) tests using Prompts V1–V3. Historical models are "
        "not automatically enabled for new classification requests."
    )
    _historical_results(models)


if __name__ == "__main__":
    render()
