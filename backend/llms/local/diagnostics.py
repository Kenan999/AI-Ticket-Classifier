"""Structured local-runtime errors, without prompts, credentials or exception text."""
import os
import sqlite3
import traceback
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

def database():
    return Path(os.environ.get("EVALUATION_DB_PATH",
        str(Path(__file__).resolve().parents[3] / "results/llm_configuration_results/history.sqlite3")))

def record(ident, model, stage, status, exc):
    location = database()
    location.parent.mkdir(parents=True, exist_ok=True)
    frames = [{"file":Path(f.filename).name, "line":f.lineno, "function":f.name}
              for f in traceback.extract_tb(exc.__traceback__)] if exc else []
    event = {"request_id":ident, "model":model, "stage":stage, "http_status":status,
             "error_type":type(exc).__name__ if exc else "RuntimeBusy",
             "message": "Local model busy" if status == 503 else
                        "Local request rejected" if status == 400 else "Local inference failed",
             "created_at":datetime.now(timezone.utc).isoformat(), "frames":frames}
    import json
    with closing(sqlite3.connect(location, timeout=5)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS local_runtime_errors (request_id TEXT PRIMARY KEY, event_json TEXT NOT NULL)")
        db.execute("INSERT INTO local_runtime_errors VALUES (?,?)", (ident,json.dumps(event)))
    return event

def get(ident):
    import json
    location = database()
    if not location.is_file():
        return None
    with closing(sqlite3.connect(location.resolve().as_uri()+"?mode=ro",uri=True,timeout=5)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='local_runtime_errors'").fetchone():
            return None
        row=db.execute("SELECT event_json FROM local_runtime_errors WHERE request_id=?",(ident,)).fetchone()
    return json.loads(row[0]) if row else None
