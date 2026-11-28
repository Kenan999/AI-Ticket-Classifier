"""Persist and retrieve the review threshold; no HTTP or UI dependencies."""
import json
from pathlib import Path

from backend.core.review_threshold import DEFAULT, validate_threshold

PATH = Path(__file__).resolve().parents[2] / "results" / "review_threshold.json"


def get_threshold():
    try:
        value = json.loads(PATH.read_text(encoding="utf-8"))["threshold"]
        return validate_threshold(value)
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT


def set_threshold(value):
    value = validate_threshold(value)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = PATH.with_suffix(".tmp")
    temp.write_text(json.dumps({"threshold": value}), encoding="utf-8")
    temp.replace(PATH)
    return get_threshold()
