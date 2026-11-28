"""Criteria-aware, read-only model performance summaries.

Classification CSVs measure accuracy and Macro-F1; separate historical
functional checks measure whole-suite elapsed seconds. These sources are not
interchangeable and we do not infer missing timings or effects of settings.
"""
from __future__ import annotations

from .historical_evaluations import TESTS, PROMPTS


def performance_rows(
    models, recorded_runs, suite_results, *, mode="final", prompt="V3",
    min_accuracy=90, max_suite_seconds=40,
):
    """One row per archived model; no invented metrics for missing records."""
    if mode not in TESTS or prompt not in PROMPTS:
        raise ValueError("Unknown dataset mode or prompt version")
    if not 0 <= min_accuracy <= 100 or max_suite_seconds <= 0:
        raise ValueError("Invalid performance criteria")
    recorded = {(row["model"], row["mode"], row["prompt"]): row
                for row in recorded_runs}
    suite = {row["model"]: row for row in suite_results}
    rows = []
    for model in models:
        key = model["model"]
        result = recorded.get((key, mode, prompt))
        check = suite.get(key, {})
        # These results are *not* per-request inference latency; they measure
        # the total elapsed time of eight heterogeneous functional checks.
        seconds = (
            check.get("seconds")
            if check.get("status") == "Measured"
            and check.get("count") == 8 and check.get("total") == 8
            else None
        )
        accuracy = result["accuracy_pct"] if result else None
        if accuracy is None:
            status = "No dataset measurement"
        elif accuracy < min_accuracy:
            status = "Below accuracy threshold"
        elif seconds is None:
            status = "Timing not measured"
        elif seconds > max_suite_seconds:
            status = "Above time threshold"
        else:
            status = "Meets both criteria"
        rows.append({
            "Model": model["label"],
            "Provider": model["provider"].title(),
            "Model ID": key,
            "Accuracy (%)": accuracy,
            "Macro-F1": result["macro_f1"] if result else None,
            "Correct / tickets": (
                f'{result["correct"]}/{result["tickets"]}' if result else "—"
            ),
            "8-check suite (s)": seconds,
            "Checks passed": (
                f'{check["passed"]}/8' if seconds is not None else "Not measured"
            ),
            "Criteria": status,
        })
    return sorted(rows, key=lambda row: (
        row["Accuracy (%)"] is None,
        -(row["Accuracy (%)"] or 0),
        row["Model"],
    ))
