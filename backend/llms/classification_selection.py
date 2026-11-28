"""Shared active-model shortlist for the application and new evaluations.

Older models remain in the registry for reading saved tests and historical runs.
A missing runtime shortlist uses the reviewed project defaults, so a fresh
checkout exposes the same active models as the dashboards. Archived models
remain available through the full registry and historical evaluation methods.
"""
import json
from pathlib import Path
from .local_catalog import selection_options

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "results/classification_selection.json"
DEFAULT_ACTIVE_MODEL_IDS = ("gemini", "openai:gpt-4.1", "local:qwen3")


def selected_options(path=None):
    """Return only active registered models; keep the legacy registry intact."""
    options = selection_options()
    target = DEFAULT_PATH if path is None else Path(path)
    if target.exists():
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"model_ids"}:
            raise ValueError("Invalid project model shortlist")
        ids = payload["model_ids"]
    else:
        ids = list(DEFAULT_ACTIVE_MODEL_IDS)
    registered = {item["id"]: item for item in options}
    if (not isinstance(ids, list) or not 1 <= len(ids) <= len(options)
            or any(not isinstance(x, str) or x not in registered for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Project shortlist must contain unique registered models")
    return [registered[ident] for ident in ids]


def selected_order(priority_path, selection_path):
    """Use only enabled classification models; keep other catalog entries intact."""
    from .classification_priority import get_order
    order, active = get_order(priority_path)
    choices = selected_options(selection_path)
    allowed = {item["id"] for item in choices}
    filtered = [item for item in order if item["model_id"] in allowed]
    if not filtered:
        filtered = [{"provider": item["provider"], "model_id": item["id"]} for item in choices]
        active = False
    return filtered, active
