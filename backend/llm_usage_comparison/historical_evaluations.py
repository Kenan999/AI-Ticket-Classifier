"""Read-only historical classification runs for the comparison dashboard.

These CSVs are separate from the three development *phases*. Smoke,
validation and final are dataset sizes, not a claim about deployment or
post-training effects. The files are local, ignored evaluation artefacts.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results" / "llm_configuration_results" / "historical_evaluations"
TESTS = {"smoke": 45, "validation": 180, "final": 1800}
PROMPTS = ("V1", "V2", "V3")
REQUIRED = {"ticket_id", "expected", "predicted", "model_version", "prompt_version", "correct", "error"}


def _macro_f1(actual, predicted):
    """Macro-F1 over the labels in the ground truth, including failed predictions."""
    labels = sorted(set(actual))
    per_label = []
    for label in labels:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        denominator = 2 * tp + fp + fn
        per_label.append(2 * tp / denominator if denominator else 0.0)
    return sum(per_label) / len(per_label) if per_label else 0.0


def load_runs(root=None, *, models):
    """Return verified model/prompt/mode summaries and errors, without changing files.

    All model definitions must come from the historical registry, not
    from a runtime shortlist. Do not substitute estimates for missing CSVs.
    """
    location = ROOT if root is None else Path(root)
    registered = {(m["provider"], m["model"]): m for m in models}
    results = []
    errors = []
    seen = set()

    for mode, expected_count in TESTS.items():
        folder = location / mode
        for file in sorted(folder.glob("*.csv")):
            try:
                with file.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
                        raise ValueError("Missing required result columns")
                    rows = list(reader)
                if len(rows) != expected_count:
                    raise ValueError(f"Expected {expected_count} tickets, found {len(rows)}")
                ids = [r["ticket_id"] for r in rows]
                if len(set(ids)) != len(rows) or any(not ident for ident in ids):
                    raise ValueError("Duplicate or missing ticket IDs")
                versions = {r["prompt_version"] for r in rows}
                if len(versions) != 1 or next(iter(versions)) not in PROMPTS:
                    raise ValueError("Ambiguous or unsupported prompt version")
                version = next(iter(versions))
                identities = {r["model_version"] for r in rows}
                if len(identities) != 1:
                    raise ValueError("A run contains multiple models")
                full_id = next(iter(identities))
                if not full_id.endswith(":batch-v1"):
                    raise ValueError("Unknown model version or batch identity")
                provider, marker, model = full_id[:-len(":batch-v1")].partition(":")
                if not marker or (provider, model) not in registered:
                    raise ValueError("Unknown model in historical result")
                key = (mode, provider, model, version)
                if key in seen:
                    raise ValueError("Duplicate model / prompt / dataset run")
                actual = [r["expected"] for r in rows]
                predicted = [r["predicted"] for r in rows]
                correct = []
                for r, actual_label, predicted_label in zip(rows, actual, predicted):
                    value = r["correct"].strip().lower()
                    if value not in {"true", "false", "1", "0"}:
                        raise ValueError("Invalid correctness flag")
                    passed = value in {"true", "1"}
                    if passed != (actual_label == predicted_label):
                        raise ValueError("Correctness flag contradicts labels")
                    correct.append(passed)
                seen.add(key)
                record = registered[(provider, model)]
                count = sum(correct)
                results.append({
                    "model": model,
                    "label": record["label"],
                    "provider": provider,
                    "mode": mode,
                    "prompt": version,
                    "tickets": expected_count,
                    "correct": count,
                    "errors": sum(bool(r["error"].strip()) for r in rows),
                    "accuracy": count / expected_count,
                    "accuracy_pct": 100 * count / expected_count,
                    "macro_f1": _macro_f1(actual, predicted),
                    "source": file.name,
                })
            except (OSError, UnicodeError, csv.Error, ValueError) as exc:
                # Reject invalid runs rather than plotting misleading measurements.
                errors.append(f"{file.name}: {exc}")
    return results, errors
