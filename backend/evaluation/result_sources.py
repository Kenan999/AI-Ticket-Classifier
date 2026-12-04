"""Read-only source resolver for the ORIGINAL Evaluation comparison tables.

Automated sweep files are saved separately from single-run result files.
For the current automated sweep, completed recovery results take precedence
over completed original results; failed or partial runs contribute no metrics.
No CSV or database is ever changed by this module.
"""
import json
import sqlite3
from pathlib import Path
from backend.evaluation import sweep
from backend.evaluation.evaluate import PROVIDERS, results_path

ROOT = Path(__file__).resolve().parents[2]
from backend.evaluation.recovery_paths import CLOUD_STATUS, LOCAL_STATUS


# GLOB uses the existing UNIQUE legacy_key index for this exact-case prefix.
# LIKE defaults to a case-insensitive scan on the binary-collated index.
SERVER_FINAL_IMPORT_QUERY = """SELECT method,model,prompt_version,config_json
    FROM evaluation_runs
    WHERE status='completed' AND mode='final'
      AND legacy_key GLOB 'server-import-final:gemini-3.5-flash-lite:*'
    ORDER BY started_at DESC"""


def guarded_file(raw, base):
    """Only read real .csv files owned by the given evaluation results directory."""
    if not isinstance(raw, str) or not raw.endswith(".csv"):
        return None
    try:
        real = Path(raw).resolve(strict=True)
        root = base.resolve(strict=True)
        if real != root and root not in real.parents:
            return None
        if not real.is_file():
            return None
        return real
    except (OSError, ValueError):
        return None


def matches(method, model, prompt):
    details = PROVIDERS.get(method)
    return bool(details and details.get("model") == model
                and details.get("prompt_version") == prompt)


def with_verified_server_imports(index):
    """Use completed, checksum-verified server finals without rewriting sweep history.

    Only registered imports from the Mac evaluation-history database qualify.
    A successful current sweep or recovery is kept in preference to a prior import.
    """
    import hashlib
    import sqlite3
    from backend.evaluation import history

    location = history.path()
    if not location.is_file():
        return index
    try:
        with sqlite3.connect(location.resolve().as_uri() + "?mode=ro", uri=True, timeout=5) as db:
            records = db.execute(SERVER_FINAL_IMPORT_QUERY).fetchall()
    except (OSError, sqlite3.Error):
        return index

    for method, model, prompt, raw_config in records:
        if method not in ('gemini-v1', 'gemini-v2', 'gemini-v3') or not matches(method, model, prompt):
            continue
        key = method, 'final'
        if index.get(key, {}).get('status') == 'completed' and index[key].get('path'):
            continue
        try:
            config = json.loads(raw_config)
            if config.get('origin') != 'verified deployed-server final CSV':
                continue
            path = results_path(method, 'final', batch=True)
            if (config.get('source_file') != str(path.relative_to(ROOT))
                    or config.get('source_sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
                continue
        except (OSError, ValueError, TypeError, KeyError):
            continue
        index[key] = {'path': path, 'status': 'completed',
                      'source': 'verified server final import', 'model': model,
                      'prompt': prompt, 'batch': True}
    return index


def latest_automated_snapshot():
    """Keep the saved 72-test matrix visible while a later single test runs.

    The toolbar needs the most recent job for its Stop button; result tables
    instead need the most recent *automated* job. Never change active tasks.
    """
    current = sweep.snapshot()
    if current and current["job"].get("kind") == "automated":
        return current
    location = sweep.database_path()
    if not location.is_file():
        return None
    try:
        with sqlite3.connect(location.resolve().as_uri() + "?mode=ro", uri=True, timeout=5) as db:
            match = db.execute("""SELECT id FROM sweeps WHERE kind='automated'
                                  ORDER BY created_at DESC LIMIT 1""").fetchone()
    except (OSError, sqlite3.Error):
        return None
    return sweep.snapshot(match[0]) if match else None


def source_index():
    """Map (method, mode) to the newest sweep/recovery source, if any.

    A failed original run is explicitly mapped to status failed. It does not
    quietly fall back to an unrelated older manual CSV. A recovered success
    replaces its display source, not the original historical record.
    """
    snapshot = latest_automated_snapshot()
    if not snapshot:
        return with_verified_server_imports({})
    job = snapshot["job"]
    index = {}
    sweep_dir = sweep.output_root() / job["id"]
    for task in snapshot["tasks"]:
        method, mode = task["method"], task["mode"]
        if not matches(method, task["model"], task["prompt"]):
            continue
        outcome = task["status"]
        file = (guarded_file(task.get("result_file"),sweep_dir)
                if outcome == "completed" else None)
        index[(method,mode)] = {
            "path": file, "status": outcome, "source": "original sweep",
            "model": task["model"], "prompt": task["prompt"],
            "sweep_id": job["id"],"batch":bool(job["batch"]),
        }

    recoveries = (
        (CLOUD_STATUS, ROOT / "results/evaluation/recovery_runs", "cloud recovery", "cloud"),
        (LOCAL_STATUS, ROOT / "results/evaluation/local_recovery_runs", "local recovery", "local"),
    )
    for filename, directory, label, kind in recoveries:
        try:
            record = json.loads(filename.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            continue
        if record.get("original_sweep_id") != job["id"]:
            continue
        tasks = record.get("tasks", [])
        if kind == "local":
            if not isinstance(tasks, dict):
                continue
            tasks = list(tasks.values())
        if not isinstance(tasks,list):
            continue
        for item in tasks:
            if not isinstance(item,dict) or item.get("status") != "completed":
                continue
            method,mode = item.get("method"),item.get("mode")
            key = (method,mode)
            base = index.get(key)
            if not base or not matches(method,item.get("model"),item.get("prompt")):
                continue
            if (item.get("model") != base["model"] or item.get("prompt") != base["prompt"]):
                continue
            # Never accept a partially completed run; both ticket counts and
            # the file contents will be checked when the CSV is loaded.
            expected = {"smoke":45,"validation":180,"final":1800}.get(mode)
            count = item.get("completed_tickets") if kind == "cloud" else item.get("ticket_count")
            if count != expected:
                continue
            file = guarded_file(item.get("result_file"),directory)
            if not file:
                continue
            index[key] = {**base, "path":file,"status":"completed",
                          "source":label,"batch":True}
    return with_verified_server_imports(index)


def result_source(method, mode, index, batch=True):
    """The existing UI's selected mode, method and batch must all match."""
    original = results_path(method,mode,batch=batch)
    record = index.get((method,mode))
    if not record or not batch or not record.get("batch"):
        return (original if original.is_file() else None,"manual / prior result",None)
    if record["status"] == "completed" and record["path"]:
        return record["path"],record["source"],"completed"
    return None,record["source"],record["status"]
