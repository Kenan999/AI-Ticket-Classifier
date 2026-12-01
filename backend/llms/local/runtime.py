"""Loopback MLX runtime: one model resident, isolated prompt cache per request."""
import gc
import json
import os
import threading
import secrets
import hmac
from uuid import uuid4
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from backend.environment_config import apply_project_env
apply_project_env()
from backend.llms.local_catalog import CATALOG, installed

LOCK = threading.Lock()
CURRENT = {"id": None, "model": None, "tokenizer": None}
CONTROL_TOKEN = None

def complete(payload):
    CURRENT["stage"] = "load_runtime"
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler, make_logits_processors
    CURRENT["stage"] = "validate_request"
    item = next((x for x in CATALOG if x["model"] == payload.get("model")), None)
    if item is None or not installed(item):
        raise ValueError("Requested model is not installed or allowed")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 100:
        raise ValueError("Invalid messages")
    if any(not isinstance(m, dict) or m.get("role") not in ("system","user","assistant") or not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("Only text chat messages are supported")
    runtime = item["runtime"]
    maximum = payload.get("max_tokens", runtime["default_max_tokens"])
    if isinstance(maximum,bool) or not isinstance(maximum,int) or not 1 <= maximum <= runtime["max_output_tokens"]:
        raise ValueError("Invalid output limit")
    if payload.get("stream") or payload.get("tools"):
        raise ValueError("This application runtime supports non-streaming text requests")
    if CURRENT["id"] != item["id"]:
        CURRENT.update(id=None, model=None, tokenizer=None)
        gc.collect()
        mx.clear_cache()
        path = Path.home()/".cache/huggingface/hub"/("models--"+item["model"].replace("/","--"))/"snapshots"/item["revision"]
        CURRENT["stage"] = "load_model"
        model, tokenizer = load(str(path))
        CURRENT.update(id=item["id"], model=model, tokenizer=tokenizer)
    CURRENT["stage"] = "tokenize"
    tokenizer = CURRENT["tokenizer"]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if len(prompt)+maximum > runtime["context_budget_tokens"]:
        raise ValueError("Request exceeds the local 8192-token operational budget")
    from backend.llms.inference import validate
    controls = {key: payload[key] for key in (
        "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed", "stop"
    ) if key in payload}
    validate("local", item["model"], controls)
    temperature = payload.get("temperature", runtime["default_temperature"])
    sampling = {key: payload[key] for key in ("top_p", "top_k", "min_p") if key in payload}
    repetition = payload.get("repetition_penalty", 1.0)
    seed = payload.get("seed")
    stop = payload.get("stop", [])
    if "response_format" in payload:
        fmt = payload["response_format"]
        if not isinstance(fmt, dict) or fmt != {"type": "json_object"}:
            raise ValueError("Only response_format json_object is supported")
    else:
        fmt = None
    # A seeded request uses its own explicit PRNG seed while this runtime lock is held.
    if seed is not None:
        mx.random.seed(seed)
    processors = (make_logits_processors(repetition_penalty=repetition)
                  if repetition != 1.0 else [])
    chunks = []
    last = None
    matched_stop = None
    CURRENT["stage"] = "generate"
    generator = stream_generate(
        CURRENT["model"], tokenizer, prompt, max_tokens=maximum,
        sampler=make_sampler(temp=temperature, **sampling),
        **({"logits_processors": processors} if processors else {})
    )
    try:
        for part in generator:
            chunks.append(part.text)
            last = part
            if stop:
                content = "".join(chunks)
                matches = [(content.find(value), value) for value in stop if value in content]
                if matches:
                    position, matched_stop = min(matches, key=lambda pair: pair[0])
                    chunks = [content[:position]]
                    break
    finally:
        generator.close()
    if last is None:
        raise RuntimeError("Model returned no tokens")
    answer = "".join(chunks)
    if fmt is not None:
        try:
            parsed = json.loads(answer)
        except (TypeError, ValueError) as exc:
            raise ValueError("Local model did not produce a valid JSON object") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Local model did not produce a JSON object")
    inference = {
        "temperature": temperature, "max_tokens": maximum,
        "context_budget_tokens": runtime["context_budget_tokens"],
        "top_p": sampling.get("top_p", 0.0), "top_k": sampling.get("top_k", 0),
        "min_p": sampling.get("min_p", 0.0),
        "repetition_penalty": repetition, "seed": seed, "stop": stop,
        "stop_matched": matched_stop, "json_mode": "validated_post_generation" if fmt else "not_requested",
        "constrained_decoding": False
    }
    return {"model": item["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                         "finish_reason": "stop" if matched_stop else (last.finish_reason or "length")}],
            "usage": {"prompt_tokens": last.prompt_tokens,
                      "completion_tokens": last.generation_tokens,
                      "total_tokens": last.prompt_tokens + last.generation_tokens},
            "_inference": inference}

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, value):
        data=json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def report_error(self, ident, model, stage, status, exc=None):
        from backend.llms.local.diagnostics import record
        try:
            event = record(ident, model, stage, status, exc)
            self.respond(status, {"error":event["message"], "request_id":ident, "diagnostic":event})
        except Exception:
            # A full disk must not hide the original inference failure.
            self.respond(status, {"error":"Local inference failed; diagnostic storage unavailable", "request_id":ident})

    def do_GET(self):
        if re.fullmatch(r"/v1/errors/[0-9a-f]{32}", self.path):
            from backend.llms.local.diagnostics import get
            event = get(self.path.rsplit("/",1)[-1])
            return self.respond(200 if event else 404, event or {"error":"Diagnostic not found"})
        if self.path != "/v1/models":
            return self.respond(404,{"error":"Not found"})
        self.respond(200,{"object":"list","data":[{"id":x["model"],"object":"model"} for x in CATALOG if installed(x)]})
    def do_POST(self):
        if self.path == "/_internal/stop":
            # Authenticated owner-local shutdown, distinct from classification.
            token = self.headers.get("X-Local-Runtime-Token", "")
            if (self.client_address[0] not in ("127.0.0.1", "::1")
                    or not CONTROL_TOKEN or not hmac.compare_digest(token, CONTROL_TOKEN)):
                return self.respond(403, {"error": "Forbidden"})
            self.respond(202, {"status": "stopping"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != "/v1/chat/completions":
            return self.respond(404,{"error":"Not found"})
        ident = uuid4().hex
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=131072:raise ValueError("Invalid request size")
            payload=json.loads(self.rfile.read(n))
            if not isinstance(payload,dict):raise ValueError("Expected object")
        except (ValueError,TypeError) as exc:
            return self.report_error(ident, None, "parse_request", 400, exc)
        model = next((x["model"] for x in CATALOG if x["model"] == payload.get("model")), None)
        if not LOCK.acquire(timeout=5):
            return self.report_error(ident, model, "queue", 503)
        try:
            result=complete(payload)
            self.respond(200,result)
        except ValueError as exc:
            self.report_error(ident, model, CURRENT.get("stage", "inference"), 400, exc)
        except Exception as exc:
            self.report_error(ident, model, CURRENT.get("stage", "inference"), 500, exc)
        finally:LOCK.release()

if __name__ == "__main__":
    from backend.llms.local.control import publish_token, clear_token
    port = int(os.getenv("LOCAL_LLM_PORT", "18642"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    CONTROL_TOKEN = secrets.token_urlsafe(48)
    publish_token(CONTROL_TOKEN, port)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        server.server_close()
        clear_token(CONTROL_TOKEN)
