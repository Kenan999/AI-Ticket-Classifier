"""Read-only, comparable input/output check evidence for the model lab.

This is functional test evidence, NOT dataset-evaluation accuracy and not model
fine-tuning. Rank a local and a cloud winner independently, only among models
that completed the exact selected check set. Never equate sample size with
representative chat quality.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .simulator import available_models

ROOT = Path(__file__).resolve().parents[2]
# Single current functional-check suite. The older "Original run" file remains
# on disk but is not shown or selected in the UI.
SOURCES = {
    "current": ROOT / "results/verification-all-models-recheck/features.json",
}
CHECKS = {
    "Normal conversation": (
        "natural greeting without retrieval",
        "mixed greeting and issue routing",
        "conversation memory",
    ),
    "Customer replies": (
        "customer order facts",
        "policy retrieval and text generation",
    ),
    "Ticket workflow": (
        "support dashboard classification",
        "ticket persistence",
        "customer question RAG classification",
    ),
}
ALL_CHECKS = tuple(check for names in CHECKS.values() for check in names)
SCENARIOS = {
    "All 8 input/output checks": ALL_CHECKS,
    **CHECKS,
    **{name: (name,) for name in ALL_CHECKS},
}
PHASES = ("Phase 1", "Phase 2", "Phase 3")


def load_evidence(*, path=None):
    """Read the saved functional suite only, with no provider calls or writes."""
    if not SOURCES:
        raise ValueError("Unknown evidence run")
    source = Path(path) if path is not None else next(iter(SOURCES.values()))
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("models"), list):
        raise ValueError("Invalid functional verification report")
    return document


def summarize(models, report, scenario="All 8 input/output checks"):
    """Actual pass counts + durations for exactly matching check sets.

    Missing model/check, duplicate checks or missing timing remains unranked.
    """
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    selected = SCENARIOS[scenario]
    by_model = {item["model"]: item for item in report["models"]
                if isinstance(item, dict) and isinstance(item.get("model"), str)}
    output = []
    for model in models:
        observed = by_model.get(model["model"])
        if observed is None:
            output.append({**model, "status": "Not tested", "passed": None,
                           "count": 0, "total": len(selected), "seconds": None,
                           "ratio": None, "checks": [], "winner": ""})
            continue
        check_list = observed.get("checks") or []
        per_check = {}
        for item in check_list:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            per_check.setdefault(item["name"], []).append(item)
        group = [per_check.get(name, []) for name in selected]
        if (any(len(matches) != 1 for matches in group)
                or any(not isinstance(matches[0].get("passed"), bool)
                       or isinstance(matches[0].get("seconds"), bool)
                       or not isinstance(matches[0].get("seconds"), (int, float))
                       or not math.isfinite(matches[0]["seconds"])
                       or matches[0]["seconds"] < 0
                       for matches in group if matches)):
            output.append({**model, "status": "Incomplete", "passed": None,
                           "count": len([matches for matches in group if matches]),
                           "total": len(selected), "seconds": None,
                           "ratio": None, "checks": [], "winner": ""})
            continue
        checks = [matches[0] for matches in group]
        passed = sum(item["passed"] for item in checks)
        output.append({
            **model, "status": "Measured", "passed": passed,
            "count": len(selected), "total": len(selected),
            "seconds": round(sum(item["seconds"] for item in checks), 6),
            "ratio": passed / len(selected), "checks": checks, "winner": "",
        })
    return output


def winners(rows):
    """Highest check pass count; tie-break by lower total measured suite time.

    A tie on both remains a co-winner, never decided by list order.
    Models missing any check are not ranked; no cross-provider conflation.
    """
    result = {}
    for provider_group, providers in (("cloud", {"openai", "gemini"}),
                                      ("local", {"local"})):
        candidates = [r for r in rows
                      if r["provider"] in providers and r["status"] == "Measured"]
        if not candidates:
            result[provider_group] = []
            continue
        top = max(row["passed"] for row in candidates)
        fastest = min(row["seconds"] for row in candidates if row["passed"] == top)
        result[provider_group] = [
            row for row in candidates
            if row["passed"] == top and abs(row["seconds"] - fastest) < 0.000001
        ]
    return result


def display_cells(rows, phase_names, *, picked_winners):
    """Return all registered models across displayed phases, no fabricated values."""
    results = []
    for model in rows:
        for phase in phase_names:
            if phase not in PHASES:
                raise ValueError("Unknown phase")
            measured = phase == "Phase 3" and model["status"] == "Measured"
            if measured:
                winner = ("★ Best cloud" if any(
                    r["key"] == model["key"] for r in picked_winners["cloud"])
                          else "★ Best local" if any(
                    r["key"] == model["key"] for r in picked_winners["local"])
                          else "")
                result = f"{model['passed']}/{model['total']} · {model['seconds']:.2f} s"
                status = winner or "Measured"
            else:
                winner = ""
                status = ("Unmeasured" if phase != "Phase 3"
                          else model["status"])
                result = "—"
            results.append({
                "Model": model["label"], "Provider": model["provider"].title(),
                "Phase": phase, "Result": result, "Status": status,
                "Winner": winner,
                "Passed": model["passed"] if measured else None,
                "Total": model["total"] if measured else None,
                "Pass rate": model["ratio"] if measured else None,
                "Time (s)": model["seconds"] if measured else None,
                "Detail": (
                    "Recorded functional I/O checks; not accuracy on real customer tickets"
                    if measured else
                    "No comparable measured run for this phase"
                    if phase != "Phase 3" else
                    "No comparable complete I/O check suite for this model"
                ),
            })
    return results
