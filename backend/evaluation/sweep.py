"""Persistent, provider-limited batch evaluation queue for the Mac dashboard.

Three independent FIFO lanes (local, OpenAI, Gemini). Exactly one task per
provider can run at a time. The Streamlit process only starts/reads/cancels a
separate worker; page refresh never owns the actual evaluation. No credentials
are written to this database. All CSV exports are kept in a unique sweep folder.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.evaluation.cancel import EvaluationCancelled
from backend.evaluation.evaluate import (
    MODES, PROVIDERS, PROJECT_ROOT, accuracy, load_env, load_mode_tickets,
    macro_f1, results_path, run_evaluation, save_results, EvaluationFailed,
)

LANES = ("local", "openai", "gemini")
PROMPTS = ("V1", "V2", "V3")
TERMINAL = ("completed", "completed_with_errors", "failed", "skipped", "cancelled", "interrupted")
_ACTIVE = ("queued", "running", "stopping")
CANCEL_PENDING = ("queued", "running", "stopping")
ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


def now():
    return datetime.now(timezone.utc).isoformat()


def database_path():
    return Path(os.environ.get(
        "EVALUATION_SWEEP_DB_PATH",
        str(PROJECT_ROOT / "results/evaluation/sweeps.sqlite3"),
    ))


def output_root():
    return Path(os.environ.get(
        "EVALUATION_SWEEP_RESULTS_DIR",
        str(PROJECT_ROOT / "results/evaluation/sweeps"),
    ))


@contextmanager
def connection():
    with closing(sqlite3.connect(database_path(), timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        with db:
            yield db


def setup():
    location = database_path()
    location.parent.mkdir(parents=True, exist_ok=True)
    with connection() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sweeps(
                id TEXT PRIMARY KEY, status TEXT NOT NULL,
                created_at TEXT NOT NULL, finished_at TEXT,
                modes_json TEXT NOT NULL, batch INTEGER NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                worker_pid INTEGER, error TEXT,
                kind TEXT NOT NULL DEFAULT 'automated');
            CREATE TABLE IF NOT EXISTS sweep_tasks(
                id TEXT PRIMARY KEY, sweep_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                provider TEXT NOT NULL, method TEXT NOT NULL,
                model TEXT NOT NULL, prompt TEXT NOT NULL,
                mode TEXT NOT NULL, status TEXT NOT NULL,
                ticket_count INTEGER NOT NULL,
                completed_count INTEGER NOT NULL DEFAULT 0,
                request_count INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                error_count INTEGER NOT NULL DEFAULT 0,
                accuracy REAL, macro_f1 REAL,
                result_file TEXT, error TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                started_at TEXT, finished_at TEXT,
                UNIQUE(sweep_id, method, mode));
            CREATE INDEX IF NOT EXISTS sweep_task_sequence
                ON sweep_tasks(sweep_id,provider,ordinal);
            CREATE TABLE IF NOT EXISTS sweep_requests(
                task_id TEXT NOT NULL,
                request_number INTEGER NOT NULL,
                status TEXT NOT NULL,
                tickets INTEGER NOT NULL,
                attempts INTEGER,
                error TEXT,
                recorded_at TEXT NOT NULL,
                PRIMARY KEY(task_id,request_number));
        """)


def model_choices(include_archived=False):
    """New sweeps run active models; explicit historical jobs can replay old IDs."""
    from backend.llms.classification_selection import selected_options
    from backend.llms.local_catalog import selection_options
    from backend.evaluation.evaluate import cloud_method_id
    from backend.llms.registry import default_model
    models = selection_options() if include_archived else selected_options()
    result = []
    for item in models:
        provider, model = item["provider"], item["model"]
        alias = ("local-" + item["local_model"] if provider == "local"
                 else provider if model == default_model(provider)
                 else cloud_method_id(provider, model))
        result.append({"provider":provider, "id":alias, "model":model,
                       "available":item["installed"] if provider == "local" else True})
    return result

def plan(modes=("smoke",), *, choices=None, methods=None):
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError("Unrecognized or duplicate evaluation mode")
    selection = model_choices(include_archived=methods is not None) if choices is None else choices
    if methods is not None:
        methods = set(methods)
        if not methods or not methods.issubset(PROVIDERS):
            raise ValueError("Invalid evaluation method selection")
    tasks = []
    ordinal = 0
    for lane in LANES:
        for item in selection:
            if item["provider"] != lane:
                continue
            for prompt in PROMPTS:
                method = f"{item['id']}-{prompt.lower()}"
                if method not in PROVIDERS or PROVIDERS[method].get("provider") != lane:
                    raise ValueError(f"Model has no evaluation adapter: {item['model']}")
                if methods is not None and method not in methods:
                    continue
                for mode in modes:
                    ordinal += 1
                    tasks.append(dict(
                        id=uuid4().hex, ordinal=ordinal, provider=lane,
                        method=method, model=item["model"], prompt=prompt, mode=mode,
                        status="queued" if item["available"] else "skipped",
                        ticket_count=45 if mode == "smoke" else 180 if mode == "validation" else 1800,
                        error=None if item["available"] else "Local model not installed",
                    ))
    if methods is not None and set(t["method"] for t in tasks) != methods:
        raise ValueError("Selected evaluation method does not match the registry")
    return tasks


def _expired_worker(db):
    """A crashed worker cannot permanently block a new sweep."""
    for job in db.execute(
        "SELECT id,worker_pid FROM sweeps WHERE status IN ('queued','running','stopping')"
    ).fetchall():
        pid = job["worker_pid"]
        if pid:
            try:
                os.kill(pid, 0)
                continue
            except ProcessLookupError:
                pass
            except PermissionError:
                continue
        elif (datetime.now(timezone.utc) - datetime.fromisoformat(
                db.execute("SELECT created_at FROM sweeps WHERE id=?", (job["id"],)).fetchone()[0]
            )).total_seconds() < 20:
            continue
        db.execute("UPDATE sweeps SET status='interrupted',finished_at=?,error=? WHERE id=?",
                   (now(), "Worker not running", job["id"]))
        db.execute(
            "UPDATE sweep_tasks SET status='interrupted',finished_at=?,error=? "
            "WHERE sweep_id=? AND status IN ('queued','running')",
            (now(), "Worker not running", job["id"]),
        )


def create(modes=("smoke",), batch=True, *, choices=None, methods=None, spawn=True):
    """Start one durable sweep. No provider calls occur until the worker runs."""
    setup()
    items = plan(modes, choices=choices, methods=methods)
    job_id = uuid4().hex
    kind = "single" if methods is not None and len(set(methods)) == 1 and len(tuple(modes)) == 1 else "automated"
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        _expired_worker(db)
        active = db.execute(
            "SELECT id FROM sweeps WHERE status IN ('queued','running','stopping') LIMIT 1"
        ).fetchone()
        if active:
            raise RuntimeError("An automated evaluation is already running")
        db.execute(
            "INSERT INTO sweeps(id,status,created_at,modes_json,batch,kind) VALUES(?,?,?,?,?,?)",
            (job_id, "queued", now(), json.dumps(tuple(modes)), int(bool(batch)), kind),
        )
        db.executemany(
            """INSERT INTO sweep_tasks(
                id,sweep_id,ordinal,provider,method,model,prompt,mode,
                status,ticket_count,error) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            [(t["id"], job_id, t["ordinal"], t["provider"], t["method"], t["model"],
              t["prompt"], t["mode"], t["status"], t["ticket_count"], t["error"]) for t in items],
        )
        if spawn:
            try:
                worker = subprocess.Popen(
                    [sys.executable, "-m", "backend.evaluation.sweep", "--worker", job_id],
                    cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, close_fds=True,
                )
            except OSError:
                db.execute("UPDATE sweeps SET status='failed',finished_at=?,error=? WHERE id=?",
                           (now(), "Failed to start evaluation worker", job_id))
                raise
            db.execute("UPDATE sweeps SET worker_pid=? WHERE id=?", (worker.pid, job_id))
    return job_id


def snapshot(job_id=None):
    setup()
    with connection() as db:
        _expired_worker(db)
        if job_id is None:
            job = db.execute(
                "SELECT * FROM sweeps ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        else:
            if not ID_PATTERN.fullmatch(job_id):
                raise ValueError("Invalid sweep ID")
            job = db.execute("SELECT * FROM sweeps WHERE id=?", (job_id,)).fetchone()
        if job is None:
            return None
        items = [dict(row) for row in db.execute(
            "SELECT * FROM sweep_tasks WHERE sweep_id=? ORDER BY ordinal", (job["id"],)
        )]
        requests = [dict(r) for r in db.execute(
            """SELECT r.* FROM sweep_requests AS r
               JOIN sweep_tasks AS t ON t.id=r.task_id
               WHERE t.sweep_id=?
               ORDER BY r.recorded_at DESC,r.request_number DESC LIMIT 12""",
            (job["id"],),
        )]
        tallies = {r["status"]:r["count"] for r in db.execute(
            """SELECT r.status,COUNT(*) AS count FROM sweep_requests AS r
               JOIN sweep_tasks AS t ON t.id=r.task_id
               WHERE t.sweep_id=? GROUP BY r.status""",
            (job["id"],),
        )}
        # A recovered request is successful overall, but its earlier attempts
        # still failed. Aggregate ALL recorded requests, not just the last 12.
        details = db.execute(
            """SELECT
                 COALESCE(SUM(CASE WHEN r.status='success' AND r.attempts > 1
                              THEN 1 ELSE 0 END),0) AS recovered,
                 COALESCE(SUM(CASE WHEN r.status='success'
                              THEN MAX(COALESCE(r.attempts,1)-1,0)
                              WHEN r.status='failed' THEN COALESCE(r.attempts,0)
                              ELSE 0 END),0) AS failed_attempts
               FROM sweep_requests AS r
               JOIN sweep_tasks AS t ON t.id=r.task_id
               WHERE t.sweep_id=?""",
            (job["id"],),
        ).fetchone()
        tallies["recovered"] = int(details["recovered"])
        tallies["failed_attempts"] = int(details["failed_attempts"])
        return {"job": dict(job), "tasks": items,
                "recent_requests": list(reversed(requests)),
                "request_tallies": tallies}


def stop(job_id):
    """Stop the entire sweep. An in-flight call may finish before cancellation."""
    if not ID_PATTERN.fullmatch(job_id):
        raise ValueError("Invalid sweep ID")
    with connection() as db:
        db.execute(
            "UPDATE sweeps SET cancel_requested=1,status='stopping' "
            "WHERE id=? AND status IN ('queued','running')", (job_id,))
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='cancelled',"
            "finished_at=?,error='Stop requested' WHERE sweep_id=? AND status='queued'",
            (now(), job_id))
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='stopping' "
            "WHERE sweep_id=? AND status='running'", (job_id,))


def stop_task(job_id, task_id):
    """Cancel one queued/active model+prompt+test, not its siblings."""
    if not ID_PATTERN.fullmatch(job_id) or not ID_PATTERN.fullmatch(task_id):
        raise ValueError("Invalid job/task ID")
    with connection() as db:
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='cancelled',"
            "finished_at=?,error='Stop requested' "
            "WHERE sweep_id=? AND id=? AND status='queued'",
            (now(),job_id,task_id))
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='stopping' "
            "WHERE sweep_id=? AND id=? AND status='running'",
            (job_id,task_id))


def stop_lane(job_id, provider):
    """Cancel an entire provider's pending/active work, other lanes continue."""
    if not ID_PATTERN.fullmatch(job_id) or provider not in LANES:
        raise ValueError("Invalid job/provider")
    with connection() as db:
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='cancelled',"
            "finished_at=?,error='Provider lane stopped' "
            "WHERE sweep_id=? AND provider=? AND status='queued'",
            (now(),job_id,provider))
        db.execute(
            "UPDATE sweep_tasks SET cancel_requested=1,status='stopping' "
            "WHERE sweep_id=? AND provider=? AND status='running'",
            (job_id,provider))


def is_stopping(job_id, task_id=None):
    with connection() as db:
        row = db.execute(
            "SELECT cancel_requested FROM sweeps WHERE id=?", (job_id,)
        ).fetchone()
        if row and row[0]:
            return True
        if task_id is None:
            return False
        row = db.execute(
            "SELECT cancel_requested FROM sweep_tasks WHERE sweep_id=? AND id=?",
            (job_id,task_id)).fetchone()
        return bool(row and row[0])


def task_status(task_id):
    with connection() as db:
        row = db.execute("SELECT status FROM sweep_tasks WHERE id=?", (task_id,)).fetchone()
        return row[0] if row else "interrupted"


def _task_update(task_id, **values):
    if not values:
        return
    names = {"status", "started_at", "finished_at", "ticket_count", "completed_count", "request_count",
             "retry_count", "error_count", "accuracy", "macro_f1", "result_file", "error"}
    if not set(values).issubset(names):
        raise ValueError("Invalid task update")
    with connection() as db:
        db.execute(
            "UPDATE sweep_tasks SET " + ",".join(f"{name}=?" for name in values)
            + " WHERE id=?", (*values.values(), task_id),
        )


def _record_request(task_id, report):
    """Persist safe, per-request outcomes; never store request text or API keys."""
    number = int(report["number"])
    status = report["status"]
    tickets = int(report["tickets"])
    attempts = report.get("attempts")
    if number < 1 or status not in ("success", "failed") or tickets < 1:
        raise ValueError("Invalid request progress")
    if attempts is not None:
        attempts = int(attempts)
        if attempts < 0:
            raise ValueError("Invalid request attempt count")
    error = str(report.get("error", ""))[:200] if status == "failed" else None
    with connection() as db:
        db.execute(
            """INSERT INTO sweep_requests(
                task_id,request_number,status,tickets,attempts,error,recorded_at)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(task_id,request_number) DO UPDATE SET
                status=excluded.status,tickets=excluded.tickets,
                attempts=excluded.attempts,error=excluded.error,
                recorded_at=excluded.recorded_at""",
            (task_id,number,status,tickets,attempts,error,now()),
        )


def job_kind(job_id):
    with connection() as db:
        row=db.execute("SELECT kind FROM sweeps WHERE id=?", (job_id,)).fetchone()
        return row[0] if row else "automated"


def _run_lane(job_id, provider, tasks, batch):
    """Sequential in each lane; distinct lanes execute concurrently."""
    env = load_env()  # The API keys never enter the sweep database.
    for task in tasks:
        if task_status(task["id"]) in TERMINAL:
            continue
        if is_stopping(job_id, task["id"]):
            _task_update(task["id"], status="cancelled", error="Stop requested",
                         finished_at=now())
            continue
        _task_update(task["id"], status="running", started_at=now())
        run_env = dict(env)
        run_env["LOCAL_LLM_MODEL" if provider == "local" else provider.upper() + "_MODEL"] = task["model"]
        try:
            tickets, _ = load_mode_tickets(task["mode"])
            _task_update(task["id"], ticket_count=len(tickets))

            def progress(state):
                _task_update(task["id"], completed_count=int(state["completed"]),
                             request_count=int(state["requests"]),
                             retry_count=int(state.get("retries", 0)),
                             error_count=int(state.get("errors", 0)))

            results = run_evaluation(
                tickets, provider=task["method"], batch=batch, mode=task["mode"],
                environment=run_env, cancel_requested=lambda: is_stopping(job_id, task["id"]),
                progress=progress, fail_fast=True,
                request_outcome=lambda event: _record_request(task["id"], event),
            )
            # Each sweep has immutable filenames: never overwrite manual CSVs.
            filename = f"{task['mode']}_{task['method']}_{'batch' if batch else 'single'}.csv"
            if not re.fullmatch(r"[A-Za-z0-9_-]+\.csv", filename):
                raise ValueError("Unsafe result filename")
            destination = output_root() / job_id / filename
            if destination.exists():
                raise FileExistsError("Sweep output already exists")
            save_results(results, destination)
            # Standard single-model evaluation still updates its usual dashboard CSV,
            # but only after a completed run and via atomic replace.
            if job_kind(job_id) == "single" and not is_stopping(job_id, task["id"]):
                primary = results_path(task["method"],task["mode"],batch=batch,
                                       model=run_env.get("LOCAL_LLM_MODEL"))
                primary.parent.mkdir(parents=True,exist_ok=True)
                with NamedTemporaryFile(dir=primary.parent,suffix=".csv",delete=False) as tmp:
                    temp = Path(tmp.name)
                try:
                    save_results(results, temp)
                    temp.replace(primary)
                finally:
                    temp.unlink(missing_ok=True)
            failures = [str(row.get("error", "")) for row in results if row.get("error")]
            if len(failures) == len(results) and failures:
                status = "failed"
            elif failures:
                status = "completed_with_errors"
            else:
                status = "completed"
            reason = failures[0][:220] if failures else None
            _task_update(
                task["id"], status=status, finished_at=now(),
                completed_count=len(results), error_count=len(failures),
                accuracy=accuracy(results) if status != "failed" else None,
                macro_f1=macro_f1(results) if status != "failed" else None,
                result_file=str(destination), error=reason,
            )
        except EvaluationFailed as exc:
            # The failed test ends; the next queued model/prompt/test proceeds.
            # No incomplete data replaces the previous result CSV.
            _task_update(task["id"], status="failed", finished_at=now(),
                         error=str(exc)[:240])
        except EvaluationCancelled:
            _task_update(task["id"], status="cancelled", error="Stop requested",
                         finished_at=now())
        except Exception as exc:
            _task_update(task["id"], status="failed", finished_at=now(),
                         error=f"Evaluation failed: {type(exc).__name__}")


def run(job_id):
    """Executed by a separate process so Streamlit refresh does not cancel work."""
    if not ID_PATTERN.fullmatch(job_id):
        raise ValueError("Invalid sweep ID")
    setup()
    with connection() as db:
        entry = db.execute("SELECT * FROM sweeps WHERE id=?", (job_id,)).fetchone()
        if entry is None:
            raise ValueError("Unknown sweep")
        if entry["status"] not in _ACTIVE:
            raise RuntimeError("Sweep already finished")
        if not entry["cancel_requested"]:
            db.execute("UPDATE sweeps SET status='running',worker_pid=? WHERE id=?",
                       (os.getpid(), job_id))
        tasks = [dict(t) for t in db.execute(
            "SELECT * FROM sweep_tasks WHERE sweep_id=? ORDER BY ordinal", (job_id,)
        )]
        batch = bool(entry["batch"])
    try:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="evaluation-lane") as executor:
            jobs = [
                executor.submit(_run_lane, job_id, lane,
                                [t for t in tasks if t["provider"] == lane], batch)
                for lane in LANES
            ]
            for future in jobs:
                future.result()
        with connection() as db:
            cancelled = bool(db.execute(
                "SELECT cancel_requested FROM sweeps WHERE id=?", (job_id,)
            ).fetchone()[0])
            db.execute("UPDATE sweep_tasks SET status=?,finished_at=?,error=? "
                       "WHERE sweep_id=? AND status='queued'",
                       ("cancelled" if cancelled else "interrupted", now(),
                        "Stop requested" if cancelled else "Task was not executed", job_id))
            unfinished = db.execute(
                "SELECT COUNT(*) FROM sweep_tasks WHERE sweep_id=? AND "
                "status IN ('failed','skipped','completed_with_errors','interrupted')",
                (job_id,),
            ).fetchone()[0]
            db.execute(
                "UPDATE sweeps SET status=?,finished_at=? WHERE id=?",
                ("cancelled" if cancelled else "completed_with_errors" if unfinished else "completed",
                 now(), job_id),
            )
    except BaseException as exc:
        with connection() as db:
            db.execute("UPDATE sweeps SET status='interrupted',finished_at=?,error=? WHERE id=?",
                       (now(), type(exc).__name__, job_id))
            db.execute("UPDATE sweep_tasks SET status='interrupted',finished_at=? "
                       "WHERE sweep_id=? AND status IN ('queued','running')", (now(), job_id))
        raise


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "--worker" or not ID_PATTERN.fullmatch(sys.argv[2]):
        raise SystemExit("Use the dashboard to start an automated evaluation")
    run(sys.argv[2])


if __name__ == "__main__":
    main()
