"""Shared local storage for the receiver and automatic request recording."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .database import database_path
from .metrics import request_metrics


def clean(value, secrets=()):
    if isinstance(value, dict):
        return {k: clean(v, secrets) for k, v in value.items()
                if str(k).lower().replace("-", "_") not in {
                    "authorization", "api_key", "apikey", "x_goog_api_key",
                    "token", "access_token", "password", "secret", "headers", "cookie"}}
    if isinstance(value, list):
        return [clean(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
    return value


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def connect(config):
    path = database_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    timeout = min(0.1, max(0.0, float(config.get("recording", {}).get("sqlite_timeout_seconds", 0.05))))
    return sqlite3.connect(path, timeout=timeout)


def schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS observations (
        id TEXT PRIMARY KEY, source TEXT NOT NULL, provider TEXT NOT NULL,
        model TEXT NOT NULL, request_json TEXT NOT NULL, response_json TEXT,
        error_json TEXT, created_at TEXT NOT NULL, completed_at TEXT, run_id TEXT
    )""")
    if "run_id" not in {r[1] for r in db.execute("PRAGMA table_info(observations)")}:
        db.execute("ALTER TABLE observations ADD COLUMN run_id TEXT")
    db.execute("CREATE INDEX IF NOT EXISTS observations_run ON observations(run_id)")


def start(config, *, ident, source, provider, model, request, run_id, created_at):
    from backend.llms.provenance import snapshot
    request = dict(request)
    from backend.llms.inference import requested
    actual = request.get("payload", request)
    request["_observation"] = {
        **request.get("_observation", {}),
        "model_provenance": snapshot(provider, model),
        "requested_inference": request.get("_observation", {}).get("requested_inference", requested(provider, model, actual)),
    }
    from backend.evaluation.history import transport_start
    transport_start(ident, provider, model, request, created_at)
    with closing(connect(config)) as db, db:
        schema(db)
        db.execute("""INSERT INTO observations
            (id,source,provider,model,request_json,created_at,run_id)
            VALUES (?,?,?,?,?,?,?)""",
            (ident,source,provider,model,json.dumps(request,ensure_ascii=False),created_at,run_id))


def finish(config, ident, response, error, completed_at):
    from backend.evaluation.history import transport_finish
    transport_finish(ident, response, error, completed_at)
    with closing(connect(config)) as db, db:
        row = db.execute("SELECT provider,model,created_at FROM observations WHERE id=? AND completed_at IS NULL",
                         (ident,)).fetchone()
        if row is None:
            return
        # Direct chat callers preserve raw provider usage; give them the same
        # metrics as traced requests without replacing captured transport data.
        try:
            elapsed = max(0.0, (datetime.fromisoformat(completed_at) - datetime.fromisoformat(row[2])).total_seconds())
            derived = request_metrics(row[0], row[1], response, elapsed, {}, config)
            if isinstance(response, dict):
                response = {**response, "_observation": {**derived, **response.get("_observation", {})}}
            if isinstance(error, dict):
                error = {**error, "_observation": {**derived, **error.get("_observation", {})}}
        except (TypeError, ValueError, KeyError, OverflowError):
            # A malformed metric must not hide the actual response or error.
            pass
        db.execute("""UPDATE observations SET response_json=?,error_json=?,completed_at=?
            WHERE id=? AND completed_at IS NULL""",
            (json.dumps(response,ensure_ascii=False) if response is not None else None,
             json.dumps(error,ensure_ascii=False) if error is not None else None,
             completed_at,ident))


def annotate_run(config, run_id, metadata):
    with closing(connect(config)) as db, db:
        for ident, raw in db.execute("SELECT id,request_json FROM observations WHERE run_id=?",(run_id,)).fetchall():
            request = json.loads(raw)
            request.setdefault("_observation", {}).update(metadata)
            db.execute("UPDATE observations SET request_json=? WHERE id=?",
                       (json.dumps(request,ensure_ascii=False),ident))
