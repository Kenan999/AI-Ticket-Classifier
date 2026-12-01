"""Real operational classifier load checks: 1, 2, then 3 independent calls.

Independent of dataset Evaluation, prompts comparisons, ticket persistence and
chat history. Never runs provider requests on import, slider changes or Save.
One explicit UI action authorizes six small classification calls for one model.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean
from threading import Barrier
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4
import json
import os
import re
import sqlite3

from backend.core.categories import CATEGORY_GUIDANCE, DATASET_CATEGORIES
from backend.llms.inference import validate
from backend.llms.prompts import render_prompt


# Synthetic fictional shop messages, not drawn from test/validation data.
TICKETS = (
    "I cannot log in to my account and need to reset my password.",
    "Where can I track the delivery status of my order?",
    "How can I request a refund for a returned item?",
)
CONCURRENCY_LEVELS = (1, 2, 3)
MAX_RESPONSE_BYTES = 32768


def database_path():
    raw = os.getenv("LLM_CONCURRENCY_BENCHMARK_DB", "").strip()
    return (Path(raw).expanduser() if raw else
            Path(__file__).resolve().parents[2] / "results" /
            "llm_configuration_results" / "concurrency_benchmarks.sqlite3")


def fingerprint(settings):
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()[:16]


def readiness(provider, model):
    """Return reason for disabled live button, without exposing API keys."""
    if provider == "openai":
        return (None if os.getenv("OPENAI_API_KEY", "").strip() else
                "OpenAI API key is not configured here.")
    if provider == "gemini":
        return (None if os.getenv("GEMINI_API_KEY", "").strip() else
                "Gemini API key is not configured here.")
    if provider == "local":
        from backend.llms.local.config import configured_model, configured_endpoint
        if model != configured_model():
            return "This local model is not the currently loaded model."
        endpoint = urlsplit(configured_endpoint())
        if (endpoint.scheme != "http" or endpoint.hostname not in
                ("127.0.0.1", "localhost") or not endpoint.port):
            return "Local model endpoint is not a valid loopback HTTP address."
        return None
    return "Unsupported model provider."


def payload_for(provider, model, ticket, settings):
    """Construct an isolated V3 single-ticket request with draft settings.

    No model configuration is written. Avoid global monkey-patching of adapters.
    """
    overrides = validate(provider, model, settings)
    instructions = render_prompt(
        "V3", provider, DATASET_CATEGORIES,
        category_guidance=CATEGORY_GUIDANCE,
    )
    if provider == "local":
        # Mirror the separate local classifier's extra instructions.
        instructions += "\nConfidence must be a JSON number between 0 and 1, never a word. "
        instructions += ("ORDER includes checking where an existing order is, its status "
                         "and tracking; DELIVERY covers general delivery methods and timeframes.")
    user = json.dumps({"ticket": ticket})
    if provider == "gemini":
        payload = {
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0, "maxOutputTokens": 256,
                "responseMimeType": "application/json",
            },
        }
        target = payload["generationConfig"]
        keys = {
            "max_output_tokens": "maxOutputTokens",
            "top_p": "topP",
            "presence_penalty": "presencePenalty",
            "frequency_penalty": "frequencyPenalty",
        }
    else:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": user},
            ],
        }
        if provider == "openai":
            payload.update({
                "temperature": 0,
                "max_completion_tokens": 256,
                "response_format": {"type": "json_object"},
            })
            keys = {"max_output_tokens": "max_completion_tokens"}
        else:
            payload.update({"stream": False, "max_tokens": 256})
            keys = {"max_output_tokens": "max_tokens"}
        target = payload
    for name, value in overrides.items():
        target[keys.get(name, name)] = value
    return payload


def _extract(provider, document):
    if not isinstance(document, dict):
        raise ValueError("Invalid response envelope")
    if provider == "gemini":
        candidates = document["candidates"]
        text = "".join(part["text"] for part in candidates[0]["content"]["parts"])
    else:
        text = document["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("Invalid content")
        text = text.strip().replace("<|im_end|>", "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    prediction = json.loads(text)
    if (not isinstance(prediction, dict)
            or prediction.get("category") not in DATASET_CATEGORIES
            or isinstance(prediction.get("confidence"), bool)
            or not isinstance(prediction.get("confidence"), (float, int))
            or not 0 <= prediction["confidence"] <= 1):
        raise ValueError("Invalid classification schema")
    return True


def _send(provider, model, ticket, settings, *, timeout):
    from backend.llms.local.config import configured_endpoint
    data = json.dumps(payload_for(provider, model, ticket, settings)).encode("utf-8")
    if provider == "openai":
        endpoint = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    elif provider == "gemini":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", model):
            raise ValueError("Invalid model name")
        endpoint = ("https://generativelanguage.googleapis.com/v1beta/models/"
                    + quote(model, safe="._-") + ":generateContent")
        headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    else:
        endpoint = configured_endpoint()
        if urlsplit(endpoint).hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("Local endpoint is not loopback")
        headers = {}
    req = Request(endpoint, data=data, method="POST",
                  headers={"Content-Type": "application/json", **headers})
    with urlopen(req, timeout=timeout) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("Response exceeded safety limit")
    return _extract(provider, json.loads(body))


def _send_with_usage(provider, model, ticket, settings, *, timeout):
    """Real model call returning only safe usage metadata, never response text."""
    from backend.llms.local.config import configured_endpoint
    payload = payload_for(provider, model, ticket, settings)
    data = json.dumps(payload).encode("utf-8")
    if provider == "openai":
        endpoint = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    elif provider == "gemini":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", model):
            raise ValueError("Invalid model name")
        endpoint = ("https://generativelanguage.googleapis.com/v1beta/models/"
                    + quote(model, safe="._-") + ":generateContent")
        headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    else:
        endpoint = configured_endpoint()
        if urlsplit(endpoint).hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("Local endpoint is not loopback")
        headers = {}
    req = Request(endpoint, data=data, method="POST",
                  headers={"Content-Type": "application/json", **headers})
    with urlopen(req, timeout=timeout) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("Response exceeded safety limit")
    document = json.loads(body)
    _extract(provider, document)
    # Classification text and input tickets are deliberately not stored.
    return {"valid": True, "observation_response": {
        "model": document.get("model"), "modelVersion": document.get("modelVersion"),
        "usage": document.get("usage", {}),
        "usageMetadata": document.get("usageMetadata", {}),
        "classification_valid": True,
    }}


def _single(slot, gate, provider, model, settings, transport, timeout, tickets):
    try:
        gate.wait(timeout=5)
    except Exception:
        now = datetime.now(timezone.utc).isoformat()
        return {"ticket_slot": slot, "success": False, "latency_s": None,
                "error": "barrier", "started_at": now, "completed_at": now,
                "http_status": None, "telemetry": None}
    started_at = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    telemetry = None
    http_status = None
    try:
        outcome = transport(provider, model, tickets[slot], settings, timeout=timeout)
        valid = outcome.get("valid") if isinstance(outcome, dict) else outcome
        if not valid:
            raise ValueError("Invalid classification schema")
        telemetry = outcome.get("observation_response") if isinstance(outcome, dict) else None
        http_status = 200
    except HTTPError as exc:
        # Status only; never read or expose provider response/error bodies.
        error = f"http_{exc.code}"
        http_status = exc.code
    except TimeoutError:
        error = "timeout"
    except URLError as exc:
        error = ("timeout" if isinstance(exc.reason, TimeoutError)
                 else "network")
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        error = "invalid_response"
    except OSError:
        error = "network"
    except Exception:
        # Keep errors opaque; no secrets, ticket text or provider output in history.
        error = "request_error"
    else:
        error = None
    elapsed = round(perf_counter() - start, 5)
    return {"ticket_slot": slot, "success": error is None,
            "latency_s": elapsed, "error": error, "http_status": http_status,
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "telemetry": telemetry}


def run_benchmark(provider, model, settings, *, transport=None,
                  timeout=30, levels=CONCURRENCY_LEVELS, tickets=TICKETS):
    """Perform levels 1,2,3 as parallel independent calls for each level."""
    settings = validate(provider, model, settings)
    if not (1 <= timeout <= 120):
        raise ValueError("Timeout outside supported benchmark range")
    if (not isinstance(tickets, (tuple, list)) or not 1 <= len(tickets) <= 3
            or any(not isinstance(ticket, str) or not ticket.strip()
                   or len(ticket) > 2000 for ticket in tickets)):
        raise ValueError("Provide one to three nonempty test tickets (max 2000 characters each)")
    if any(not isinstance(n, int) or isinstance(n, bool)
           or n < 1 or n > len(tickets) for n in levels):
        raise ValueError("Invalid concurrency level")
    if transport is None:
        message = readiness(provider, model)
        if message:
            raise ValueError(message)
        transport = _send

    rows = []
    started = datetime.now(timezone.utc).isoformat()
    run_id = uuid4().hex
    for n in levels:
        gate = Barrier(n)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="classifier-load") as pool:
            futures = [pool.submit(_single, slot, gate, provider, model, settings,
                                   transport, timeout, tickets)
                       for slot in range(n)]
            checks = [future.result() for future in as_completed(futures)]
        wall = round(perf_counter() - start, 5)
        durations = [item["latency_s"] for item in checks
                     if item["latency_s"] is not None]
        rows.append({
            "run_id": run_id, "started_at": started,
            "provider": provider, "model": model,
            "settings": settings, "fingerprint": fingerprint(settings),
            "concurrency": n, "requests": n,
            "succeeded": sum(item["success"] for item in checks),
            "errors": sum(not item["success"] for item in checks),
            "timeouts": sum(item["error"] == "timeout" for item in checks),
            "invalid": sum(item["error"] == "invalid_response" for item in checks),
            "wall_s": wall,
            "mean_latency_s": round(mean(durations), 5) if durations else None,
            "slowest_s": max(durations) if durations else None,
            "details": sorted(checks, key=lambda x: x["ticket_slot"]),
        })
    return rows


def save_benchmark(rows, path=None):
    if not rows:
        raise ValueError("No benchmark results to save")
    destination = Path(path) if path is not None else database_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(destination, timeout=5) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS operational_load_runs (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            started_at TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            settings_json TEXT NOT NULL,
            concurrency INTEGER NOT NULL CHECK (concurrency BETWEEN 1 AND 3),
            requests INTEGER NOT NULL,
            succeeded INTEGER NOT NULL,
            errors INTEGER NOT NULL,
            timeouts INTEGER NOT NULL,
            invalid INTEGER NOT NULL,
            wall_s REAL NOT NULL,
            mean_latency_s REAL,
            slowest_s REAL,
            details_json TEXT NOT NULL
        )""")
        for row in rows:
            db.execute("""INSERT INTO operational_load_runs VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                uuid4().hex, row["run_id"], row["started_at"],
                row["provider"], row["model"], row["fingerprint"],
                json.dumps(row["settings"], sort_keys=True),
                row["concurrency"], row["requests"], row["succeeded"],
                row["errors"], row["timeouts"], row["invalid"],
                row["wall_s"], row["mean_latency_s"], row["slowest_s"],
                json.dumps(row["details"]),
            ))
    return destination


def latest_results(path=None):
    destination = Path(path) if path is not None else database_path()
    if not destination.exists():
        return []
    try:
        with sqlite3.connect("file:" + str(destination.resolve()) + "?mode=ro",
                             uri=True, timeout=2) as db:
            records = db.execute("""SELECT run_id,started_at,provider,model,
                fingerprint,settings_json,concurrency,requests,succeeded,errors,
                timeouts,invalid,wall_s,mean_latency_s,slowest_s
                FROM operational_load_runs ORDER BY started_at DESC, rowid DESC
                LIMIT 600""").fetchall()
    except (OSError, sqlite3.Error):
        return []
    seen = set()
    results = []
    for row in records:
        (run_id, date, provider, model, ident, settings_raw, n, count, good,
         bad, timeouts, invalid, wall, mean_s, slowest) = row
        key = (provider, model)
        if key in seen:
            continue
        seen.add(key)
        group = [r for r in records if r[0] == run_id and r[2] == provider
                 and r[3] == model]
        for result in sorted(group, key=lambda x: x[6]):
            (_, when, prov, name, config_hash, _config_raw, parallel,
             requests, success, errors, tm, inv, wall_s, avg_s, max_s) = result
            results.append({
                "run_id": run_id, "started_at": when, "provider": prov,
                "model": name, "fingerprint": config_hash,
                "concurrency": parallel, "requests": requests,
                "succeeded": success, "errors": errors, "timeouts": tm,
                "invalid": inv, "wall_s": wall_s,
                "mean_latency_s": avg_s, "slowest_s": max_s,
            })
    return results
