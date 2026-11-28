"""Metadata for actual LLM usage; never changes inference payloads."""
import json
import re
from urllib.error import HTTPError
from backend.observation import store

def validate_ticket_id(value):
    if value is not None and (not isinstance(value,str) or not re.fullmatch(r"[a-f0-9]{32}",value)):
        raise ValueError("Invalid ticket ID")
    return value

def request_record(payload, *, stage, provider, model, question, history,
                   timeout, ticket_id=None, session_id=None):
    from backend.llms.local_catalog import CATALOG
    metadata = {"stage":stage, "ticket_id":ticket_id, "session_id":session_id,
                "timeout_seconds":timeout, "run_kind":"conversation"}
    if provider == "local":
        metadata["runtime_defaults"] = {"temperature":0, "context_budget_tokens":8192}
        metadata["model_revision"] = next((x["revision"] for x in CATALOG if x["model"]==model),None)
    return {"stage":stage, "question":question, "history":history,
            "payload":store.clean(payload), "_observation":metadata}

def failure(error, provider):
    response = None
    detail = {"type":type(error).__name__, "message":"The model request failed"}
    if isinstance(error,HTTPError):
        detail["http_status"] = error.code
        if provider == "local":
            try:
                body = json.loads(error.read(65536))
                if isinstance(body,dict):
                    response = store.clean(body)
            except (ValueError,OSError):
                pass
    return response, detail

def stage_of(row):
    try:
        request=json.loads(row.get("request_json") or "{}")
        stage=request.get("stage") or request.get("_observation",{}).get("stage")
    except (ValueError,TypeError,AttributeError):
        stage=None
    if row.get("source")=="evaluation":return "evaluation"
    if stage:return stage
    if row.get("source")=="application":return "classification"
    return "chat-legacy" if row.get("source")=="chat" else "unknown"
