"""Durable chat API history, independent of optional LLM observation recording."""
import json
import sqlite3
from contextlib import closing
from uuid import uuid4
from backend.observation.database import database_path, load_config
from backend.observation.store import clean, timestamp


def sanitized(value):
    if isinstance(value, dict):
        return clean({k: sanitized(v) for k, v in value.items()
                      if k.lower() not in ("customer_token", "staff_token")})
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    return value


def connect():
    path = database_path(load_config())
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS chat_events (
        id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, ticket_id TEXT,
        session_id TEXT, request_json TEXT NOT NULL, result_json TEXT,
        error_json TEXT, created_at TEXT NOT NULL, completed_at TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS chat_events_ticket ON chat_events(ticket_id)")
    from backend.observation.store import schema
    schema(db)
    db.execute("DROP VIEW IF EXISTS conversation_history")
    db.execute("""CREATE VIEW conversation_history AS
        SELECT id, COALESCE(json_extract(request_json,'$._observation.ticket_id'),run_id) AS conversation_id,
        COALESCE(json_extract(request_json,'$.stage'),json_extract(request_json,'$._observation.stage'),
          CASE WHEN source='application' THEN 'classification' ELSE 'chat' END) AS step,
        provider, model, request_json, response_json AS result_json, error_json,
        created_at, completed_at,
        (julianday(completed_at)-julianday(created_at))*86400 AS duration_seconds
        FROM observations WHERE source IN ('application','chat')
        UNION ALL
        SELECT id, COALESCE(ticket_id,session_id), endpoint, NULL, NULL,
        request_json,result_json,error_json,created_at,completed_at,
        (julianday(completed_at)-julianday(created_at))*86400
        FROM chat_events
        WHERE endpoint NOT IN ('/api/support/reset-demo','/api/chat/tickets/end-conversation',
          '/api/chat/tickets/dismiss','/api/support/close')""")
    db.execute("""CREATE VIEW IF NOT EXISTS activity_history AS
        SELECT * FROM chat_events WHERE endpoint IN
        ('/api/support/reset-demo','/api/chat/tickets/end-conversation',
         '/api/chat/tickets/dismiss','/api/support/close')""")
    db.execute("CREATE TABLE IF NOT EXISTS local_runtime_errors (request_id TEXT PRIMARY KEY, event_json TEXT NOT NULL)")
    db.execute("""CREATE VIEW IF NOT EXISTS complete_history AS
        SELECT *, 'conversation' AS record_type FROM conversation_history
        UNION ALL
        SELECT id,COALESCE(ticket_id,session_id),endpoint,NULL,NULL,
          request_json,result_json,error_json,created_at,completed_at,
          (julianday(completed_at)-julianday(created_at))*86400,'activity'
        FROM activity_history
        UNION ALL
        SELECT request_id,NULL,
          'local-runtime/' || COALESCE(json_extract(event_json,'$.stage'),'unknown'),
          'local',json_extract(event_json,'$.model'),NULL,NULL,event_json,
          json_extract(event_json,'$.created_at'),json_extract(event_json,'$.created_at'),
          NULL,'runtime-error'
        FROM local_runtime_errors""")
    return db


def start(endpoint, request):
    ident = uuid4().hex
    with closing(connect()) as db, db:
        db.execute("INSERT INTO chat_events (id,endpoint,ticket_id,session_id,request_json,created_at) VALUES (?,?,?,?,?,?)",
                   (ident, endpoint, request.get("ticket_id") or request.get("id"),
                    request.get("session_id"), json.dumps(sanitized(request), ensure_ascii=False), timestamp()))
    return ident


def finish(ident, result=None, error=None):
    if ident is None:
        return
    result = sanitized(result)
    with closing(connect()) as db, db:
        db.execute("""UPDATE chat_events SET result_json=?,error_json=?,completed_at=?,
            ticket_id=COALESCE(ticket_id,?),session_id=COALESCE(session_id,?) WHERE id=?""",
            (json.dumps(result, ensure_ascii=False) if result is not None else None,
             json.dumps(error, ensure_ascii=False) if error is not None else None,
             timestamp(), result.get("ticket_id") or result.get("id") if isinstance(result,dict) else None,
             result.get("session_id") if isinstance(result,dict) else None, ident))
