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
    """One chart, with a cell for each model and each selected phase."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return None
    # The user can hide Phase 2/3 independently without losing winner metrics.
    frame["Winner class"] = frame["Winner"].map({
        "★ Best cloud": "Best cloud", "★ Best local": "Best local"
    })
    frame["Color class"] = frame["Status"]
    frame.loc[frame["Winner"] != "", "Color class"] = frame.loc[
        frame["Winner"] != "", "Winner class"
    ]
    frame.loc[
        (frame["Status"] == "Measured") &
        (frame["Passed"] < frame["Total"]), "Color class"
    ] = "Partial"
    frame["Line one"] = frame.apply(
        lambda row: row["Winner"] if row["Winner"]
        else ("✓ Recorded" if row["Status"] == "Measured"
              and row["Passed"] == row["Total"] else
              "Measured failures" if row["Status"] == "Measured" else
              "Not measured" if row["Phase"] != "Phase 1" else
              "No matching test"), axis=1
    )
    frame["Line two"] = frame.apply(
        lambda row: row["Result"] if row["Status"] == "Measured"
        else ("Awaiting LLM changes" if row["Phase"] == "Phase 2"
              else "Awaiting live comparison" if row["Phase"] == "Phase 3"
              else "No complete I/O suite"), axis=1
    )
    order = [model["label"] for model in models]
    labels = {
        "Phase 1": "1 · CURRENT MEASURED",
        "Phase 2": "2 · AFTER LLM CHANGES",
        "Phase 3": "3 · DEPLOYED TICKETS",
    }
    frame["Column"] = frame["Phase"].map(labels)
    order_phases = [labels[p] for p in phases]
    common = alt.Chart(frame).encode(
        x=alt.X("Column:N", sort=order_phases, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=12, labelPadding=10)),
        y=alt.Y("Model:N", sort=order, title=None,
                axis=alt.Axis(labelFontSize=12, labelLimit=275, labelPadding=12)),
        tooltip=[
            alt.Tooltip("Model:N"),
            alt.Tooltip("Provider:N"),
            alt.Tooltip("Phase:N"),
            alt.Tooltip("Status:N", title="Measured state"),
            alt.Tooltip("Passed:Q", title="Passed checks"),
            alt.Tooltip("Total:Q", title="Total checks"),
            alt.Tooltip("Pass rate:Q", title="Functional pass fraction", format=".1%"),
            alt.Tooltip("Time (s):Q", title="Recorded total elapsed (s)", format=".2f"),
            alt.Tooltip("Detail:N"),
        ],
    )
    tiles = common.mark_rect(cornerRadius=9, stroke="#ffffff", strokeOpacity=0.08,
                             strokeWidth=2).encode(
        color=alt.Color(
            "Color class:N", scale=alt.Scale(
                domain=list(COLORS), range=list(COLORS.values())
            ), legend=None
        )
    )
    first = common.mark_text(color="#f8fafc", fontSize=12,
                             fontWeight="bold", dy=-9).encode(text="Line one:N")
    second = common.mark_text(color="#f6f8fd", fontSize=11,
                              dy=11).encode(text="Line two:N")
    return alt.layer(tiles, first, second).properties(
        height=max(480, len(order) * 62),
        padding={"left": 12, "right": 12, "top": 10, "bottom": 12},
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
    # Historical evidence files can contain additional archived models, but
    # the active chart must use only the shared operational model shortlist.
    models = available_models()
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
      <p>Input → selected model → output. One diagram for local and cloud
      LLMs across three development phases, with real functional check
      outcomes and elapsed times where available.</p>
    </section>""")
    model_names = " · ".join(model["label"] for model in models)
    st.caption(
        f"**{len(models)} active LLMs:** {model_names}. "
        "Only these models are plotted; the test scenario counts individual "
        "checks, not additional models. Earlier results remain preserved "
        "in the historical evidence files."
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
