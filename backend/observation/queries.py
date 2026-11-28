"""Read-only SQLite queries for the Observation view."""

import sqlite3
from contextlib import closing


def _read_connection(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def load_rows(path, source):
    with _read_connection(path) as db:
        db.row_factory = sqlite3.Row
        query = "SELECT * FROM observations"
        params = []
        if source == "live_usage":
            query += " WHERE source IN ('application', 'chat')"
        elif source != "Alle":
            query += " WHERE source=?"
            params.append(source)
        query += " ORDER BY created_at DESC, id DESC"
        return [dict(row) for row in db.execute(query, params)]


def load_evaluation_summary(path):
    with _read_connection(path) as db:
        return db.execute("""
            SELECT r.id, r.started_at, r.method, r.model, r.prompt_version,
                   r.status, r.ticket_count,
                   COUNT(v.position) AS recorded,
                   SUM(CASE WHEN json_extract(v.result_json,'$.error') IS NOT NULL
                                 AND json_extract(v.result_json,'$.error') != ''
                            THEN 1 ELSE 0 END) AS failures
            FROM evaluation_runs AS r
            LEFT JOIN evaluation_results AS v ON v.run_id=r.id
            GROUP BY r.id ORDER BY r.started_at DESC LIMIT 60
        """).fetchall()


def load_evaluation_run_states(path, run_ids):
    with _read_connection(path) as db:
        markers = ",".join("?" for _ in run_ids)
        rows = db.execute(
            "SELECT observation_run_id,status FROM evaluation_runs "
            f"WHERE observation_run_id IN ({markers})",
            tuple(sorted(run_ids)),
        ).fetchall()
        return {run_id: status for run_id, status in rows}
