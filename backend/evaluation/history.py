"""Append-only evaluation history. CSV exports remain a latest-result view."""
import csv
import hashlib
import io
import json
import os
import sqlite3
from contextlib import contextmanager, closing
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
active_run = ContextVar("evaluation_history_run", default=None)

def path():
    return Path(os.environ.get("EVALUATION_DB_PATH", str(ROOT / "results/evaluation/evaluation_history.sqlite3")))

def now():
    return datetime.now(timezone.utc).isoformat()

def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

@contextmanager
def connect():
    location = path()
    location.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(location, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS evaluation_runs(
          id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,
          status TEXT NOT NULL, method TEXT NOT NULL, mode TEXT,
          model TEXT, prompt_version TEXT, batch INTEGER, ticket_count INTEGER,
          config_json TEXT NOT NULL, observation_run_id TEXT, error TEXT,
          legacy_key TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS evaluation_results(
          run_id TEXT NOT NULL, position INTEGER NOT NULL, result_json TEXT NOT NULL,
          PRIMARY KEY(run_id,position));
        CREATE TABLE IF NOT EXISTS evaluation_requests(
          id TEXT PRIMARY KEY, run_id TEXT NOT NULL, provider TEXT, model TEXT,
          request_json TEXT NOT NULL, response_json TEXT, error_json TEXT,
          created_at TEXT, completed_at TEXT);
        """)
        with db:
            yield db
    finally:
        db.close()

def snapshot(method, env, batch, tickets):
    from backend.evaluation.config import RETRY_BUDGET_SECONDS, REQUEST_INTERVAL_SECONDS
    from backend.llms.local_catalog import CATALOG
    engine = method.get("provider", "baseline")
    model = env.get(engine.upper() + "_MODEL")
    sources = {}
    for name in ["backend/evaluation/config.py", "backend/evaluation/local_batch.py",
                 "backend/evaluation/batching.py", "backend/llms/local/runtime.py",
                 "backend/llms/prompts.py", "backend/llms/local/__init__.py",
                 "backend/llms/openai/__init__.py", "backend/llms/gemini/__init__.py"]:
        p = ROOT / name
        if p.is_file():
            sources[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    allowed = ("LLM_TIMEOUT_SECONDS", "LOCAL_LLM_TIMEOUT_SECONDS",
               "EVALUATION_RETRY_BUDGET_SECONDS", "EVALUATION_BATCH_TIMEOUT_SECONDS",
               "EVALUATION_REQUEST_INTERVAL_SECONDS", "LLM_CATEGORIES")
    return {
        "profile": "Existing application configuration; no additional training",
        "model": model,
        "local_revision": next((x["revision"] for x in CATALOG if x["model"] == model), None),
        "prompt_version": method.get("prompt_version"),
        "batch": batch,
        "temperature_requested": None if engine == "baseline" else 0,
        "single_output_token_cap": None if batch or engine == "baseline" else 256,
        "batch_output_policy": ("Local: min(4096, 128 + batch_size * 80)" if engine == "local"
                                else "Provider budget with 128 + batch_size * 128") if batch else None,
        "parameter_note": "Actual request payloads are recorded below when available. Provider-side defaults/effects are not inferred.",
        "environment_overrides": {key: env[key] for key in allowed if key in env},
        "default_request_interval_seconds": REQUEST_INTERVAL_SECONDS,
        "default_retry_budget_seconds": RETRY_BUDGET_SECONDS,
        "input_sha256": hashlib.sha256(encode(tickets).encode()).hexdigest(),
        "source_sha256": sources,
    }

def start(method_name, method, env, batch, tickets, state=None, mode=None):
    ident = uuid4().hex
    config = snapshot(method, env, batch, tickets)
    with connect() as db:
        db.execute("""INSERT INTO evaluation_runs
          (id,started_at,status,method,mode,model,prompt_version,batch,ticket_count,config_json,observation_run_id)
          VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
          (ident, now(), "running", method_name, mode, config["model"], method.get("prompt_version"),
           int(batch), len(tickets), encode(config), state.get("id") if state else None))
    return ident

def append(ident, position, result):
    with connect() as db:
        db.execute("INSERT INTO evaluation_results VALUES (?,?,?)", (ident, position, encode(result)))

def capture_requests(ident, state):
    if not state or not state.get("config", {}).get("database"):
        return
    from backend.observation.database import database_path
    source = database_path(state["config"])
    if not source.is_file():
        return
    # Read-only; never create or modify the Observation database here.
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='observations'").fetchone()
        if not exists:
            return
        rows = db.execute("""SELECT id,provider,model,request_json,response_json,error_json,
                             created_at,completed_at FROM observations WHERE run_id=?""",
                          (state["id"],)).fetchall()
    with connect() as db:
        for row in rows:
            db.execute("INSERT OR REPLACE INTO evaluation_requests VALUES (?,?,?,?,?,?,?,?,?)",
                       (row[0], ident, *row[1:]))

def finish(ident, status, error=None):
    with connect() as db:
        db.execute("UPDATE evaluation_runs SET status=?,finished_at=?,error=? WHERE id=?",
                   (status, now(), error, ident))

def runs():
    with connect() as db:
        return [dict(r) for r in db.execute("""SELECT r.*,
          (SELECT COUNT(*) FROM evaluation_results v WHERE v.run_id=r.id) AS saved_results
          FROM evaluation_runs r ORDER BY started_at DESC""")]

def detail(ident):
    with connect() as db:
        row = db.execute("SELECT * FROM evaluation_runs WHERE id=?", (ident,)).fetchone()
        results = [json.loads(r[0]) for r in db.execute(
            "SELECT result_json FROM evaluation_results WHERE run_id=? ORDER BY position", (ident,))]
        requests = [dict(r) for r in db.execute(
            "SELECT * FROM evaluation_requests WHERE run_id=? ORDER BY created_at", (ident,))]
    return {"run": dict(row) if row else None, "results": results, "requests": requests}

def import_csvs(directory):
    """Preserve remaining legacy exports once; never invent their configuration."""
    count = 0
    for file in sorted(Path(directory).glob("*.csv")):
        raw = file.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        key = file.name + ":" + fingerprint
        with connect() as db:
            if db.execute("SELECT 1 FROM evaluation_runs WHERE legacy_key=?", (key,)).fetchone():
                continue
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            ident = uuid4().hex
            first = rows[0] if rows else {}
            started = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc).isoformat()
            config = {"profile": "Legacy CSV import", "configuration": "Unknown: not recorded in CSV",
                      "source_file": file.name, "source_sha256": fingerprint}
            db.execute("""INSERT INTO evaluation_runs
              (id,started_at,finished_at,status,method,model,prompt_version,ticket_count,config_json,legacy_key)
              VALUES (?,?,?,?,?,?,?,?,?,?)""",
              (ident, started, started, "imported", file.stem, first.get("model_version"),
               first.get("prompt_version"), len(rows), encode(config), key))
            for i, row in enumerate(rows):
                db.execute("INSERT INTO evaluation_results VALUES (?,?,?)", (ident, i, encode(row)))
            count += 1
    return count


def transport_start(ident, provider, model, request, created_at):
    run_id = active_run.get()
    if run_id is None:
        return
    with connect() as db:
        db.execute("""INSERT INTO evaluation_requests
          (id,run_id,provider,model,request_json,created_at) VALUES (?,?,?,?,?,?)""",
          (ident, run_id, provider, model, encode(request), created_at))

def transport_finish(ident, response, error, completed_at):
    if active_run.get() is None:
        return
    with connect() as db:
        db.execute("""UPDATE evaluation_requests SET response_json=?,error_json=?,completed_at=?
          WHERE id=? AND run_id=?""",
          (encode(response) if response is not None else None,
           encode(error) if error is not None else None, completed_at, ident, active_run.get()))
