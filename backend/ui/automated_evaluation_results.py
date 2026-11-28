"""Read-only view of each automated evaluation's finished test results.

The automated sweep saves successful CSVs under its own run directory, not the
single-model result paths used by the ordinary Evaluation screen. Read from
those immutable files and show both successes and failures without rewriting
the underlying test history.
"""
from pathlib import Path
import re

import streamlit as st

from backend.evaluation import sweep


def saved_result_path(job_id: str, record: dict):
    """Return a verified path inside the original sweep's result directory."""
    raw = record.get("result_file")
    if not raw or not re.fullmatch(r"[0-9a-f]{32}", str(job_id)):
        return None
    try:
        path = Path(raw).resolve(strict=True)
        folder = (sweep.output_root() / job_id).resolve(strict=True)
        if path.parent != folder or not path.name.endswith(".csv") or not path.is_file():
            return None
        return path
    except (OSError, ValueError):
        return None


def summary_rows(records):
    """Live task metadata; statuses stay exactly as recorded in the sweep DB."""
    items = []
    for r in records:
        accuracy = r.get("accuracy")
        f1 = r.get("macro_f1")
        items.append({
            "Provider": {"local": "Local", "openai": "OpenAI", "gemini": "Gemini"}.get(r["provider"], r["provider"]),
            "Model": r["model"],
            "Prompt": r["prompt"],
            "Test": {"smoke": "Smoke · 45", "validation": "Validation · 180", "final": "Final · 1,800"}.get(r["mode"], r["mode"]),
            "Status": {"completed": "Succeeded", "failed": "Failed", "completed_with_errors": "Completed with errors",
                       "running": "Running", "queued": "Queued", "cancelled": "Cancelled", "skipped": "Skipped"}.get(r["status"], r["status"]),
            "Tickets": f'{int(r["completed_count"] or 0):,} / {int(r["ticket_count"] or 0):,}',
            "Accuracy": f"{float(accuracy)*100:.2f}%" if accuracy is not None else "—",
            "Macro-F1": f"{float(f1)*100:.2f}%" if f1 is not None else "—",
            "Error": str(r.get("error") or "")[:135],
        })
    return items


def render():
    """Display the original automated results prominently, after a sweep."""
    current = sweep.snapshot()
    if not current or current["job"].get("kind") != "automated":
        return
    job, records = current["job"], current["tasks"]
    if not records:
        return
    succeeded = [r for r in records if r["status"] == "completed"]
    failed = [r for r in records if r["status"] in ("failed", "completed_with_errors")]
    active = [r for r in records if r["status"] in ("running", "queued", "stopping")]
    st.subheader("Automated evaluation results")
    st.caption(
        "Results from the original automated test matrix. Every model, prompt version, "
        "and test size is stored separately. Failed original attempts remain visible; "
        "subsequent recoveries are separate records in Evaluation history below."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Succeeded", len(succeeded))
    c2.metric("Failed", len(failed))
    c3.metric("Still running / queued", len(active))
    c4.metric("Total combinations", len(records))

    left, right = st.columns([1, 1])
    with left:
        status = st.segmented_control(
            "Show tests", ["Succeeded", "Failed", "All"],
            default="Succeeded", key="automated_results_status",
        )
    with right:
        provider = st.selectbox(
            "Provider", ["All providers", "Local", "OpenAI", "Gemini"],
            key="automated_results_provider",
        )
    visible = records
    if status == "Succeeded":
        visible = succeeded
    elif status == "Failed":
        visible = failed
    if provider != "All providers":
        visible = [r for r in visible
                   if r["provider"] == provider.lower()]
    if not visible:
        st.info("No tests match these filters.")
        return

    st.dataframe(summary_rows(visible), width="stretch", hide_index=True, height=355)
    st.caption(f"{len(visible)} tests shown. Accuracy and Macro-F1 are reported only when calculated for that run.")

    # A selector is deliberate: clicking a dataframe cell must not silently
    # start a new evaluation or overwrite the currently chosen manual test.
    available = [r for r in visible if saved_result_path(job["id"], r)]
    if not available:
        st.caption("No saved ticket-level CSV is available for this selection.")
        return
    selected_id = st.selectbox(
        "Open a completed test and its ticket-by-ticket predictions",
        options=[r["id"] for r in available],
        format_func=lambda key: next(
            (f'{r["model"]} · {r["prompt"]} · {r["mode"]} · '
             f'{r["status"]} · {100*float(r["accuracy"]):.2f}% accuracy'
             if r.get("accuracy") is not None
             else f'{r["model"]} · {r["prompt"]} · {r["mode"]} · {r["status"]}'
             for r in available if r["id"] == key), key),
        key="automated_saved_result_selection",
    )
    chosen = next((r for r in available if r["id"] == selected_id), None)
    if not chosen:
        return
    path = saved_result_path(job["id"], chosen)
    if not path:
        st.warning("This result file is not accessible.")
        return
    # This is an existing immutable sweep CSV; it is NOT the primary manual
    # results_path and will not be saved back by the dashboard.
    from backend.ui.evaluation import load_results, for_display
    rows = load_results(path)
    st.markdown(f"**{chosen['model']} · {chosen['prompt']} · {chosen['mode']}**")
    st.caption(
        f"{len(rows):,} saved ticket predictions · "
        f"{sum(bool(x.get('correct')) for x in rows):,} correct · "
        f"{sum(bool(x.get('error')) for x in rows):,} provider/format errors"
    )
    st.dataframe(for_display(rows), width="stretch", hide_index=True, height=355)
    st.download_button(
        "Download this test's predictions (CSV)",
        data=path.read_bytes(), file_name=path.name, mime="text/csv",
        key="automated_result_csv_download",
    )
