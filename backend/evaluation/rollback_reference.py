"""Read-only, aggregated historical Evaluation metrics for rollback UI.

No ticket text, user information, or individual predictions are imported.
The single GPT-4.1 result per V1/V2/V3 prompt is shown in the original
version comparison tables for each of the three Evaluation modes.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "results/evaluation/rollback_reference_summary.json"
MODES = {"smoke": 45, "validation": 180, "final": 1800}
PROMPT_METHODS = {
    "openai-gpt41-v1": "V1",
    "openai-gpt41-v2": "V2",
    "openai-gpt41-v3": "V3",
}


def _read():
    """Validate the local summary before using it for a displayed metric."""
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    if not isinstance(data, dict) or data.get("schema") != 1:
        return {}
    if (data.get("model"), data.get("provider")) != ("gpt-4.1", "openai"):
        return {}
    if data.get("original_sweep_id") != "03f6d9bafd974bf3809ea810737be3c8":
        return {}
    return data.get("tests", {}) if isinstance(data.get("tests"), dict) else {}


def metric(mode, method):
    """Return only the real, complete reference result for one prompt/mode."""
    prompt = PROMPT_METHODS.get(method)
    if mode not in MODES or not prompt:
        return None
    tests = _read().get(mode)
    if not isinstance(tests, dict):
        return None
    item = tests.get(prompt)
    if not isinstance(item, dict):
        return None
    if (item.get("model"), item.get("prompt_version"), item.get("method")) != (
        "gpt-4.1", prompt, method
    ):
        return None
    count = item.get("ticket_count")
    correct = item.get("correct_count")
    scores = item.get("scores")
    confusion = item.get("confusion")
    if (type(count) is not int or count != MODES[mode]
            or type(correct) is not int or not 0 <= correct <= count
            or not isinstance(scores, dict) or len(scores) != 9
            or not isinstance(confusion, dict)
            or not isinstance(item.get("accuracy"), (int,float))
            or not isinstance(item.get("macro_f1"), (int,float))):
        return None
    if abs(item["accuracy"] - correct / count) > 1e-8:
        return None
    if sum(sum(row.values()) for row in confusion.values()) != count:
        return None
    return item


def has_mode(mode):
    """A mode is populated only when all three prompt results are complete."""
    return mode in MODES and all(
        metric(mode, method) is not None for method in PROMPT_METHODS
    )
