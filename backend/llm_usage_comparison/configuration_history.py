"""Durable history of *saved inference overrides*, never evaluation results.

Only provider/model and supported parameter values are saved. No prompts, ticket
texts, API keys, or model response content are recorded here.
"""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.llms import inference


def history_path():
    override = os.environ.get("LLM_CONFIGURATION_HISTORY_DB_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    model_root = Path(inference.ROOT).resolve()
    installed_root = Path(inference.__file__).resolve().parent
    # Tests that substitute the model registry must not write project history.
    if model_root != installed_root:
        return model_root / "results" / "parameter_changes.sqlite3"
    return Path(__file__).resolve().parents[2] / "results" / "llm_configuration_results" / "parameter_changes.sqlite3"


def record_change(provider, model, before, after):
    """Append one event after a successful, meaningful configuration save."""
    if before == after:
        return False
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=5) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS parameter_changes (
            id TEXT PRIMARY KEY,
            changed_at TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            before_json TEXT NOT NULL,
            after_json TEXT NOT NULL
        )""")
        db.execute("""INSERT INTO parameter_changes
            (id,changed_at,provider,model,before_json,after_json)
            VALUES (?,?,?,?,?,?)""",
            (uuid4().hex, datetime.now(timezone.utc).isoformat(), provider, model,
             json.dumps(before, sort_keys=True), json.dumps(after, sort_keys=True)))
    return True


def read_changes(limit=500):
    """Return only persisted settings changes; missing history is empty, not zero impact."""
    path = history_path()
    if not path.exists():
        return []
    try:
        with sqlite3.connect("file:" + str(path.resolve()) + "?mode=ro",
                             uri=True, timeout=1) as db:
            records = db.execute("""SELECT changed_at,provider,model,before_json,after_json
                FROM parameter_changes ORDER BY changed_at DESC, rowid DESC LIMIT ?""",
                (min(max(1, int(limit)), 2000),)).fetchall()
    except (sqlite3.Error, OSError, ValueError):
        return []
    result = []
    for at, provider, model, before, after in reversed(records):
        try:
            old, new = json.loads(before), json.loads(after)
        except (TypeError, ValueError):
            continue
        if not isinstance(old, dict) or not isinstance(new, dict):
            continue
        result.append({"at": at, "provider": provider, "model": model,
                       "before": old, "after": new})
    return result


def parameter_events(events, allowed_parameters):
    """Flatten changed keys without inventing defaults for removed overrides."""
    rows = []
    allowed = set(allowed_parameters)
    for event in events:
        before, after = event["before"], event["after"]
        for parameter in sorted((set(before) | set(after)) & allowed):
            if before.get(parameter) == after.get(parameter) and (parameter in before) == (parameter in after):
                continue
            value = after.get(parameter)
            numeric = (float(value) if isinstance(value, (int, float))
                       and not isinstance(value, bool) else None)
            rows.append({
                "at": event["at"], "provider": event["provider"],
                "model": event["model"], "parameter": parameter,
                "previous": before.get(parameter, "(task default)"),
                "current": value if parameter in after else "(task default)",
                "numeric": numeric,
                "action": "Saved override" if parameter in after else "Removed override",
            })
    return rows
