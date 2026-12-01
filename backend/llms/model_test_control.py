"""Persist explicit *local* cloud-model test blocks, never provider shutdowns.

A stopped cloud model is prevented from being called by Shoply classification.
It is not evidence that OpenAI or Google actually suffered an outage.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = ROOT / "results" / "cloud_model_test_blocks.json"
_LOCK = RLock()


def stopped_ids():
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    ids = data.get("stopped_ids") if isinstance(data, dict) else None
    if not isinstance(ids, list):
        return set()
    return {value for value in ids if isinstance(value, str) and len(value) <= 128}


def is_stopped(model_id):
    return model_id in stopped_ids()


def set_stopped(model_id, stopped):
    """Atomic owner-local state change; caller validates registered model IDs."""
    if not isinstance(model_id, str) or not model_id or len(model_id) > 128:
        raise ValueError("Invalid model identifier")
    if not isinstance(stopped, bool):
        raise ValueError("Invalid stop state")
    with _LOCK:
        current = stopped_ids()
        if stopped:
            current.add(model_id)
        else:
            current.discard(model_id)
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", dir=STATE_PATH.parent,
                                    prefix=".cloud-test-blocks-", delete=False) as handle:
                temporary = Path(handle.name)
                os.chmod(temporary, 0o600)
                json.dump({"stopped_ids": sorted(current)}, handle)
                handle.write("\n")
            os.replace(temporary, STATE_PATH)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return model_id in current


def record_blocked_attempt(provider, model):
    """Record a *pre-network* test block in the active Observation run.

    No HTTP call was made, so the trace must not pretend a cloud API failed.
    The record shares a run ID with the actual successful fallback model.
    """
    from backend.observation.tracing import _run
    from backend.observation import store

    run = _run.get()
    if not run or not run.get("config"):
        return
    record_id = uuid4().hex
    metadata = {
        **run["metadata"],
        "test_blocked": True,
        "network_attempted": False,
        "failure_stage": "local_test_control",
        "request_kind": "classification_model_test_block",
    }
    now = store.timestamp()
    try:
        store.start(run["config"], ident=record_id, source=run["source"],
                    provider=provider, model=model,
                    request={"_observation": metadata}, run_id=run["id"], created_at=now)
        run["recorded"] = True
        store.finish(run["config"], record_id, response=None,
                     error={"type": "ModelStoppedForTest",
                            "message": "Blocked locally in Shoply; no cloud request was sent",
                            "_observation": {"test_blocked": True, "network_attempted": False}},
                     completed_at=store.timestamp())
    except Exception:
        # Recording must not prevent classification from continuing to fallback.
        import logging
        logging.getLogger(__name__).warning("Blocked model trace could not be recorded")
