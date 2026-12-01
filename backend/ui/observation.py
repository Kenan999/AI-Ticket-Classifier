"""Standalone, read-only Streamlit observation dashboard."""
import json
import base64
import html
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.observation.metrics import request_metrics, safe_response_headers
from backend.observation.usage import stage_of
from backend.observation.database import load_config, database_path as configured_database_path
from backend.observation.queries import load_evaluation_run_states, load_evaluation_summary, load_rows


def observation_config(models=None):
    """Receive model metadata as an object; keep local observation settings separate."""
    config = load_config()
    if models is None:
        # Composition boundary: the backend supplies the project's registry.
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from backend.llms.registry import active_model_configuration
        models = active_model_configuration(test_environment())
    from backend.llms.local_catalog import CATALOG
    config["llms"] = []
    for provider in models["llms"]:
        if provider["id"] == "local":
            for item in provider["models"]:
                config["llms"].append({
                    "id": "local", "provider": "Local", "model": item["model"],
                    "default_model": item["model"], "label": item["label"]
                })
                config.setdefault("request_limits", {})[item["model"]] = {
                    "context_tokens": 8192, "output_tokens": 4096,
                    "scope": "Lokale Laufzeitgrenze, keine Hersteller-Modellgrenze"
                }
        else:
            # Expose only the cloud model selected for new requests.
            for item in provider["models"]:
                config["llms"].append({
                    "id": provider["id"], "provider": provider["provider"],
                    "model": item["model"], "default_model": item["model"],
                    "label": item.get("label", item["model"])
                })
    return config


def active_model_filter_options():
    """Return only current project choices, never archived model definitions.

    Stored traces keep their original model identities; selecting an active
    model must not depend on what older runs happen to contain.
    """
    return sorted({(entry["id"], entry["model"])
                   for entry in observation_config()["llms"]})


def render_active_model_filter(column):
    """Always show the operational model filter, even before any trace exists."""
    options = active_model_filter_options()
    selected = st.session_state.get("obs_model_filter")
    if selected not in options:
        selected = None
        # A previous session can retain an obsolete choice after switching
        # the project's active local model.
        st.session_state["obs_model_filter"] = None

    def label(option):
        provider, model = option
        return f"{provider.title()} · {display_model(provider, model)}"

    current_label = "Alle Modelle" if selected is None else label(selected)
    with column.popover(current_label, width="stretch"):
        if st.button("Alle Modelle", key="obs-model-all", width="stretch"):
            st.session_state["obs_model_filter"] = None
            st.rerun()
        for index, option in enumerate(options):
            if st.button(label(option), key=f"obs-model-option-{index}",
                         width="stretch",
                         type="primary" if option == selected else "secondary"):
                st.session_state["obs_model_filter"] = option
                st.rerun()
    return selected


def database_path():
    config = observation_config()
    return configured_database_path(config)


def evaluation_result_summary():
    """Read historical Evaluation outcomes; these are not provider request traces."""
    from backend.evaluation.history import path as history_path

    location = history_path()
    if not location.is_file():
        st.info("No Evaluation history is available yet.")
        return
    try:
        rows = load_evaluation_summary(location)
    except (sqlite3.Error, OSError):
        st.warning("Evaluation history could not be read.")
        return
    st.subheader("Saved Evaluation test results")
    st.caption("These are actual Evaluation runs and ticket outcomes, not reconstructed token/cost traces.")
    if not rows:
        st.info("No Evaluation runs have been recorded.")
        return
    st.dataframe([{
        "Started": date[:19].replace("T", " "),
        "Model / method": model or method,
        "Prompt": prompt or "—", "Status": status,
        "Tickets": recorded, "Provider errors": errors or 0,
        "Run ID": ident,
    } for ident,date,method,model,prompt,status,total,recorded,errors in rows],
    width="stretch", hide_index=True)
    st.caption(f"{len(rows)} most recent saved runs. Full records remain in Evaluation → Run History.")


def group_kind(rows):
    """Distinguish conversations, evaluation loops, and recovered fallbacks."""
    if rows and all(row.get("source") == "chat" for row in rows):
        return "conversation"
    # An application fallback is a sequence of model calls, even when its
    # original classification request was marked run_kind=single.
    if fallback_summary(rows) is not None:
        return "loop"
    metadata = []
    for row in rows:
        try:
            request = json.loads(row.get("request_json") or "{}")
            metadata.append(request.get("_observation", {}) if isinstance(request, dict) else {})
        except (TypeError, ValueError):
            metadata.append({})
    if any(item.get("run_kind") == "parallel" for item in metadata):
        return "parallel"
    if any(item.get("run_kind") == "loop" and not item.get("batch") for item in metadata):
        return "loop"
    if metadata and all(item.get("run_kind") == "single" for item in metadata):
        return "single"
    call_ids = {item.get("call_id") for item in metadata if item.get("call_id")}
    if len(call_ids) == 1 and all(item.get("call_id") for item in metadata):
        return "single"
    return "loop" if len(rows) > 1 else "single"


def loop_marker(rows):
    """Static speech-bubble icon for multi-turn chat; original glyph for loops."""
    kind = group_kind(rows)
    if kind == "conversation":
        path = ('<path d="M5 4h14a3 3 0 0 1 3 3v10a3 3 0 0 1-3 3H9l-6 3V7a3 3 0 0 1 3-3z" '
                'fill="none" stroke="#9aa9e8" stroke-width="1.7" stroke-linejoin="round"/>'
                '<circle cx="9" cy="12" r="1.15" fill="#9aa9e8"/>'
                '<circle cx="13" cy="12" r="1.15" fill="#9aa9e8"/>'
                '<circle cx="17" cy="12" r="1.15" fill="#9aa9e8"/>')
        alt = "conversation-static"
    elif kind == "parallel":
        try:
            info = json.loads(rows[0].get("request_json") or "{}").get("_observation", {})
            count = info.get("concurrency")
        except (TypeError, ValueError, AttributeError):
            count = 2
        count = count if count in (2, 3) else 2
        ys = (7, 17) if count == 2 else (5, 12, 19)
        # Distinct parallel lanes: no turning loop arrow or fallback warning.
        path = "".join(
            f'<path d="M3 {y}H20m-4-3 4 3-4 3" fill="none" '
            f'stroke="#8b95a5" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round"/>'
            for y in ys
        )
        alt = f"parallel-{count}"
    elif kind == "loop":
        arrow = '<path d="M7 7h10v3l4-4-4-4v3H5v6h2zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2z" fill="#8b95a5"/>'
        if fallback_summary(rows) is not None:
            # Put the warning immediately beside the loop *inside one icon*.
            # Separate Markdown tokens used to wrap the word "Fallback" in
            # the table's narrow grid column, breaking the Safari layout.
            path = (
                '<g>' + arrow +
                '<animateTransform attributeName="transform" type="rotate" '
                'from="0 12 12" to="360 12 12" dur="2.8s" repeatCount="indefinite"/>'
                '</g>'
                '<circle cx="34" cy="10" r="9" fill="#ef4444"/>'
                '<text x="34" y="14.5" font-family="Arial,sans-serif" font-size="14" '
                'font-weight="bold" text-anchor="middle" fill="#fff">!</text>'
            )
            alt = "loop-animated-fallback"
        else:
            path = arrow
            alt = "loop-animated"
    else:
        path = ""
        alt = "loop-slot"
    width = 45 if alt == "loop-animated-fallback" else 24
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
           f'height="24" viewBox="0 0 {width} 24">{path}</svg>')
    return f"![{alt}](data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()})"


def display_model(provider, model):
    if provider == "local":
        from backend.llms.local_catalog import CATALOG
        label = next((item["label"] for item in CATALOG if item["model"] == model), None)
        if label:
            return label + " (4-bit)"
        if "Qwen3-4B" in str(model):
            return "Qwen3-4B (4-bit)"
    return str(model)


def provider_logo(provider, model):
    return ("qwen" if "Qwen" in str(model) else "local") if provider == "local" else provider


def provider_logos(rows):
    """Show the actual model label; only Qwen uses the Qwen logo."""
    parts = []
    for provider, model in sorted({(row["provider"], row["model"]) for row in rows}):
        if provider not in {"openai", "gemini", "local"}:
            continue
        logo = provider_logo(provider, model)
        path = ROOT / "backend" / "observation" / "assets" / (logo + ".svg")
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            image = f'<img src="data:image/svg+xml;base64,{data}" alt="{html.escape(logo)}" style="width:22px;height:22px;object-fit:contain;flex:none">'
        else:
            image = ""
        parts.append(f'<span style="display:inline-flex;align-items:center;gap:9px;min-width:0">{image}<span style="overflow-wrap:anywhere">{html.escape(display_model(provider, model))}</span></span>')
    return "<span style='display:flex;flex-wrap:wrap;gap:12px'>" + "".join(parts) + "</span>"


def provider_logos_markdown(rows):
    """Streamlit expander labels require Markdown images, not raw HTML."""
    parts = []
    for provider, model in sorted({(row["provider"], row["model"]) for row in rows}):
        logo = provider_logo(provider, model)
        path = ROOT / "backend" / "observation" / "assets" / (logo + ".svg")
        icon = ""
        if path.is_file():
            icon = f"![{logo}](data:image/svg+xml;base64,{base64.b64encode(path.read_bytes()).decode()}) "
        parts.append(icon + f"`{display_model(provider, model).replace(chr(96), '')}`")
    return " ".join(parts)


def effective_cost(row):
    if row["provider"] == "local":
        return 0.0
    return stored_metrics(row).get("estimated_standard_cost_usd")


def run_cost(rows):
    costs = [effective_cost(row) for row in rows]
    known = [cost for cost in costs if isinstance(cost, (int, float)) and not isinstance(cost, bool)]
    if not known:
        return "Kosten: unbekannt"
    suffix = " (unvollständig)" if len(known) != len(costs) else ""
    if all(row["provider"] == "local" for row in rows):
        return "$0.00 API-Kosten"
    return f"≈ ${sum(known):.6f}{suffix}"


def run_duration(rows):
    try:
        start = min(datetime.fromisoformat(r["created_at"]) for r in rows)
        pending = any(not r["completed_at"] for r in rows)
        end = datetime.now(timezone.utc) if pending else max(
            datetime.fromisoformat(r["completed_at"]) for r in rows)
        seconds = max(0, (end - start).total_seconds())
        return f"{seconds:.2f} s" + (" · läuft" if pending else "")
    except (ValueError, TypeError, KeyError):
        return "unbekannt"


def is_loop(rows):
    """Identify actual request loops, not tickets inside one batch."""
    return group_kind(rows) == "loop"


def _evaluation_run_states(groups):
    """Look up final statuses for grouped Evaluation runs on the current page.

    Recovered HTTP failures remain red at the request level, while a final
    successful run is green in the parent group.
    """
    run_ids = {
        key for key, requests in groups.items()
        if len(requests) > 1
        and all(row.get("source") == "evaluation"
                and row.get("run_id") == key for row in requests)
    }
    if not run_ids:
        return {}
    from backend.evaluation.history import path as history_path
    location = history_path()
    if not location.is_file():
        return {}
    try:
        return load_evaluation_run_states(location, run_ids)
    except (sqlite3.Error, OSError):
        return {}


def fallback_summary(rows):
    """Show an observed automatic model switch; never infer one from errors alone.

    Application metadata is added after /classify finishes. Older recorded
    fallback_used traces stay readable without the newer structured event.
    """
    if not rows or any(row.get("source") != "application" for row in rows):
        return None
    ordered = sorted(rows, key=lambda row: (row.get("created_at") or "", row.get("id") or ""))
    for row in ordered:
        try:
            metadata = json.loads(row.get("request_json") or "{}").get("_observation", {})
        except (ValueError, TypeError, AttributeError):
            continue
        if not isinstance(metadata, dict) or metadata.get("fallback_used") is not True:
            continue
        event = metadata.get("fallback_event")
        event = event if isinstance(event, dict) else {}
        result = metadata.get("classification_result")
        result = result if isinstance(result, dict) else {}
        original = event.get("from_provider") or result.get("requested_provider")
        selected = event.get("to_provider") or result.get("provider")
        if original not in {"local", "openai", "gemini"} or selected not in {"local", "openai", "gemini"}:
            continue
        first_model = next((item.get("model") for item in ordered
                            if item.get("provider") == original), None)
        final_model = next((item.get("model") for item in reversed(ordered)
                            if item.get("provider") == selected and item.get("error_json") is None), None)
        if not final_model:
            version = event.get("to_model_version") or result.get("model_version")
            if isinstance(version, str) and version.startswith(selected + ":"):
                final_model = version.split(":", 1)[1]
        labels = {"openai": "OpenAI", "gemini": "Gemini", "local": "Local"}
        from_label = display_model(original, first_model) if first_model else labels[original]
        to_label = display_model(selected, final_model) if final_model else labels[selected]
        blocked = 0
        failures = 0
        for item in ordered:
            if item.get("error_json") is None:
                continue
            try:
                meta = json.loads(item.get("request_json") or "{}").get("_observation", {})
            except (TypeError, ValueError, AttributeError):
                meta = {}
            if isinstance(meta, dict) and meta.get("test_blocked") is True:
                blocked += 1
            else:
                failures += 1
        return {
            "from": from_label, "to": to_label,
            "failed_requests": failures, "blocked_requests": blocked,
            "application_status": metadata.get("application_status"),
        }
    return None


def _group_status(rows, final_status=None):
    if final_status == "completed":
        return "success"
    if final_status in ("failed", "cancelled", "interrupted", "completed_with_errors"):
        return "error"
    if final_status in ("queued", "running", "stopping"):
        return "pending"
    # A recovered provider failure is red on its own request, but the parent
    # classification is successful after a confirmed fallback.
    fallback = fallback_summary(rows)
    if (fallback and fallback["application_status"] == 200
            and any(row.get("completed_at") and row.get("error_json") is None for row in rows)):
        return "success"
    if any(row["error_json"] is not None for row in rows):
        return "error"
    if any(not row["completed_at"] for row in rows):
        return "pending"
    return "success"


@contextmanager
def status_expander(label, rows, key, final_status=None):
    state = "error" if _group_status(rows, final_status) == "error" else "success"
    kind = group_kind(rows)
    with st.container(key=f"obs-{state}-{kind}-{key}"):
        with st.expander(label):
            yield


def status_icon(rows, final_status=None):
    state = _group_status(rows, final_status)
    if state == "error":
        return ":red[:material/cancel:]"
    if state == "pending":
        return ":material/hourglass_top:"
    return ":green[:material/check_circle:]"

def status(row):
    return "Fehler" if row["error_json"] is not None else (
        "Abgeschlossen" if row["completed_at"] else "Antwort ausstehend")




class ProviderTestError(ValueError):
    def __init__(self, details):
        self.details = details
        super().__init__(details["summary"])


def provider_error_details(exc, secrets=()):
    from urllib.error import HTTPError
    details = {"summary": "Anfrage fehlgeschlagen oder Zeitlimit erreicht."}
    if not isinstance(exc, HTTPError):
        return details
    details = {"summary": f"Provider meldet HTTP {exc.code}", "http_status": exc.code}
    if exc.headers:
        retry = exc.headers.get("Retry-After")
        if retry:
            details["retry_after"] = str(retry)[:200]
    try:
        raw = exc.read(65537)
        payload = json.loads(raw) if len(raw) <= 65536 else {}
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        if isinstance(error, dict):
            for field in ("message", "code", "type", "status"):
                if isinstance(error.get(field), (str, int)):
                    details[field] = str(error[field])[:4000]
            selected = []
            for item in error.get("details", []) if isinstance(error.get("details"), list) else []:
                if not isinstance(item, dict):
                    continue
                if item.get("@type", "").endswith("google.rpc.RetryInfo"):
                    selected.append({"retry_delay": str(item.get("retryDelay", ""))[:200]})
                elif item.get("@type", "").endswith("google.rpc.QuotaFailure"):
                    for violation in item.get("violations", [])[:20]:
                        if isinstance(violation, dict):
                            selected.append({k: str(violation[k])[:1000] for k in
                                ("quotaMetric", "quotaId", "quotaValue", "description")
                                if k in violation})
            if selected:
                details["quota_details"] = selected
    except (ValueError, OSError, TypeError, AttributeError):
        details["detail_note"] = "Keine lesbaren strukturierten Fehlerdetails erhalten."
    finally:
        exc.close()
    def redact(value):
        if isinstance(value, str):
            for secret in secrets:
                if secret:
                    value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, dict):
            return {k: redact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [redact(v) for v in value]
        return value
    return redact(details)



def stored_metrics(row):
    try:
        value = json.loads(row["error_json"] or row["response_json"] or "{}")
        return value.get("_observation", {}) if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def show_metrics(value):
    metadata = value.get("_observation", {}) if isinstance(value, dict) else {}
    if not metadata:
        st.caption("Für diesen älteren Eintrag wurden keine Transport-Metadaten erfasst.")
        return
    cost = metadata.get("estimated_standard_cost_usd")
    st.caption("Geschätzte Standardkosten: " + (f"${cost:.8f}" if cost is not None else "unbekannt"))
    st.caption(metadata.get("cost_note", ""))
    with st.expander("Anfrageinformationen · Tokens, Kosten, Laufzeit und Limits"):
        st.json(metadata)


ANSWER_TOKENS = 1024


def test_environment():
    """Observation uses the same backend/.env as Flask and Evaluation."""
    import os
    from backend.environment_config import project_settings
    return {**project_settings(), **os.environ}


def selected_model(provider, model):
    """Honor the explicitly selected registered model, including cloud alternatives."""
    if any(item["id"] == provider and item["model"] == model
           for item in observation_config()["llms"]):
        return model
    raise ValueError("Unknown or unregistered model")


def request_budget(config, model, text):
    limits = config.get("request_limits", {}).get(model, {})
    # Deliberately conservative local estimate, not provider tokenization.
    estimate = len(text.encode("utf-8")) + 32
    ceiling = limits.get("input_tokens") or limits.get("context_tokens")
    used = estimate + (ANSWER_TOKENS if limits.get("context_tokens") else 0)
    return {"model": model, "estimated_input_tokens": estimate,
            "estimate_method": "UTF-8 bytes + 32; conservative estimate, not exact",
            "answer_tokens": ANSWER_TOKENS, "limits": limits,
            "used": used, "ceiling": ceiling,
            "blocked": bool(ceiling and used > ceiling) or bool(limits.get("output_tokens", ANSWER_TOKENS) < ANSWER_TOKENS)}


def send_test(provider, model, text, run_id=None, run_kind="single"):
    """Send one explicit user-triggered request and record it via the local service."""
    import os
    from urllib.request import Request, urlopen
    config = observation_config()
    env = test_environment()
    key = env.get(provider.upper() + "_API_KEY", "").strip()
    if not key and provider != "local":
        raise ValueError("Für diesen Anbieter ist kein API-Schlüssel konfiguriert.")
    model = selected_model(provider, model)
    budget = request_budget(config, model, text)
    if budget["blocked"]:
        raise ValueError("Lokale Größenprüfung überschritten; Anfrage nicht gesendet.")
    import re
    if provider != "local" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", model):
        raise ValueError("Ungültiger Modellname.")
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        payload = {"model": model, "messages": [{"role": "user", "content": text}], "max_completion_tokens": ANSWER_TOKENS}
        headers = {"Authorization": "Bearer " + key}
    elif provider == "gemini":
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent"
        payload = {"contents": [{"role": "user", "parts": [{"text": text}]}],
                   "generationConfig": {"maxOutputTokens": ANSWER_TOKENS}}
        headers = {"x-goog-api-key": key}
    elif provider == "local":
        from backend.llms.local.config import configured_endpoint
        from backend.llms.local_catalog import CATALOG
        if model not in {x['model'] for x in CATALOG}: raise ValueError('Unknown local model')
        url = configured_endpoint()
        from urllib.parse import urlsplit
        if urlsplit(url).hostname not in ('localhost','127.0.0.1'):raise ValueError('Local endpoint required')
        payload = {'model':model,'messages':[{'role':'user','content':text}],'max_tokens':ANSWER_TOKENS,'stream':False}
        headers = {}
    else:
        raise ValueError("Anbieter wird noch nicht unterstützt.")
    settings = config["service"]
    if settings["host"] != "127.0.0.1":
        raise ValueError("Test-Monitoring ist nur lokal verfügbar.")
    base = "http://127.0.0.1:" + str(int(settings["port"]))
    def post(url, body, method="POST", headers=None, timeout=5, transport=None):
        req = Request(url, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **(headers or {})}, method=method)
        with urlopen(req, timeout=timeout) as response:
            raw = response.read(1024 * 1024 + 1)
            if transport is not None:
                transport.update(http_status=response.status, response_headers=safe_response_headers(response.headers), response_bytes=len(raw))
        if len(raw) > 1024 * 1024:
            raise ValueError("Antwort zu groß.")
        return json.loads(raw)
    import uuid
    ident = post(base + "/observations", {"source": "application", "provider": provider,
                 "model": model, "request": {**payload, "_observation": {"run_kind": run_kind, "request_budget": budget}}, "run_id": run_id or str(uuid.uuid4())})["id"]
    import time
    started = time.perf_counter()
    timeout = 90 if provider == "local" else 30
    transport = {"endpoint": url, "method": "POST", "timeout_seconds": timeout,
                 "streaming": False, "request_bytes": len(json.dumps(payload).encode()),
                 "run_id": run_id, "observation_id": ident}
    try:
        response = post(url, payload, headers=headers, timeout=timeout, transport=transport)
    except Exception as exc:
        transport["response_headers"] = safe_response_headers(getattr(exc, "headers", None))
        transport["http_status"] = getattr(exc, "code", None)
        error = provider_error_details(exc, (env.get("OPENAI_API_KEY"), env.get("GEMINI_API_KEY")))
        error["_observation"] = request_metrics(provider, model, {}, time.perf_counter()-started, transport, config)
        try:
            post(base + "/observations/" + ident, {"error": error}, method="PATCH")
        except Exception:
            error["monitoring_warning"] = "Monitoring-Abschluss konnte nicht gespeichert werden."
        raise ProviderTestError(error) from None
    response["_observation"] = request_metrics(provider, model, response, time.perf_counter()-started, transport, config)
    warning = None
    try:
        post(base + "/observations/" + ident, {"response": response}, method="PATCH")
    except Exception:
        warning = "Antwort empfangen, aber Monitoring-Abschluss konnte nicht gespeichert werden."
    return response, warning


@st.dialog("LLM testen", width="small", dismissible=False)
def test_dialog():
    config = observation_config()
    models = config.get("llms", [])
    if not models:
        st.info("Keine LLMs konfiguriert.")
        return
    st.caption("Ein direkter Modelltest, ohne Klassifizierungs-Prompt. Senden nutzt die API und speichert Anfrage und Antwort lokal.")
    mode = st.radio("Testart", ["Einzel", "Loop"], horizontal=True)
    selected = st.selectbox("LLM", range(len(models)),
        format_func=lambda i: models[i]["provider"] + " · " + selected_model(models[i]["id"], models[i]["default_model"]))
    first = st.text_area("Abfrage 1", max_chars=12000)
    second = st.text_area("Abfrage 2", max_chars=12000) if mode == "Loop" else None
    blocked = any(request_budget(config, selected_model(models[selected]["id"], models[selected]["default_model"]), text)["blocked"] for text in ([first, second] if mode == "Loop" else [first]))
    if blocked:
        st.error("Lokale Größenprüfung überschritten. Bitte Eingabe kürzen.")
    submit = st.button("Senden", disabled=blocked)
    if submit:
        st.session_state.pop("observation_test_response", None)
        inputs = [first, second] if mode == "Loop" else [first]
        if any(not text.strip() for text in inputs):
            st.warning("Bitte alle Abfragen ausfüllen.")
        else:
            import uuid
            run_id = str(uuid.uuid4())
            outcomes = []
            for number, text in enumerate(inputs, 1):
                try:
                    with st.spinner(f"Abfrage {number}/{len(inputs)} wird gesendet …"):
                        result, warning = send_test(models[selected]["id"], models[selected]["default_model"], text, run_id=run_id, run_kind="loop" if mode == "Loop" else "single")
                    outcomes.append({"number": number, "result": result, "warning": warning})
                except ProviderTestError as exc:
                    outcomes.append({"number": number, "error": exc.details})
                    if exc.details.get("http_status") == 429:
                        st.warning("Loop wegen Anbieterlimit gestoppt; weitere Abfragen wurden nicht gesendet.")
                        break
                except Exception as exc:
                    outcomes.append({"number": number, "error": {"summary": str(exc) if isinstance(exc, ValueError) else "Lokalen Observation-Dienst prüfen."}})
                    break
            st.session_state["observation_test_response"] = outcomes
    for outcome in st.session_state.get("observation_test_response", []):
        st.markdown(f"**Abfrage {outcome['number']}**")
        if outcome.get("error"):
            st.error(outcome["error"]["summary"])
            show_metrics(outcome["error"])
            st.json(outcome["error"])
            continue
        result = outcome["result"]
        show_metrics(result)
        if outcome.get("warning"):
            st.warning(outcome["warning"])
        if "choices" in result:
            answer = result["choices"][0].get("message", {}).get("content") if result["choices"] else None
        else:
            answer = "\n".join(p.get("text", "") for c in result.get("candidates", [])
                               for p in c.get("content", {}).get("parts", []))
        if answer:
            st.text(answer)
        else:
            st.info("Keine Textantwort empfangen.")
        with st.expander("Vollständige Antwort"):
            st.json(result)
    if st.button("Schließen"):
        st.session_state["observation_test_open"] = False
        st.rerun()


def model_overview():
    config = observation_config()
    st.subheader("Modelle & Anfragegrenzen")
    st.caption("Konfigurierte Modelle. Cloudgrenzen aus der Dokumentation; lokale Grenzen gelten für diese Laufzeit. Keine Live-Kontingente oder Verfügbarkeitsgarantie.")
    rows = []
    for item in config.get("llms", []):
        model = selected_model(item["id"], item["default_model"])
        limits = config.get("request_limits", {}).get(model, {})
        rows.append({"Anbieter": item["provider"], "Modell": model,
                     "Eingabegrenze (Tokens)": limits.get("input_tokens", "Nicht separat angegeben" if limits else "Unbekannt"),
                     "Kontext: Eingabe + Antwort": limits.get("context_tokens", "Nicht separat angegeben" if limits else "Unbekannt"),
                     "Max. Ausgabe (Tokens)": limits.get("output_tokens", "Unbekannt"),
                     "Antwortlimit im Test": ANSWER_TOKENS,
                     "Grenzen gelten für": limits.get("scope", "Herstellerdokumentation" if limits else "Unbekannt"),
                     "Live-Verfügbarkeit": "Nicht geprüft",
                     "Minuten-/Tageskontingent": "Nicht verfügbar"})
    st.dataframe([{k: str(v) for k, v in row.items()} for row in rows], hide_index=True, width="stretch")
    st.caption("Das Testfeld erlaubt zusätzlich maximal 12.000 Zeichen pro Anfrage. Bei Loops gilt die Grenze für jede Anfrage einzeln.")
    for item in config.get("llms", []):
        model = selected_model(item["id"], item["default_model"])
        limits = config.get("request_limits", {}).get(model, {})
        if limits.get("source"):
            st.markdown(f"[{model}: Modell-Dokumentation]({limits['source']}) · geprüft {limits['checked']}")


def normalized_observation_page(value, page_count):
    """Coerce legacy/text widget state to a valid, bounded page number."""
    try:
        page = int(value)
    except (ValueError, TypeError, OverflowError):
        page = 1
    return max(1, min(page, page_count))


def change_observation_page(delta):
    """Change the numeric page independently of the selectbox widget state."""
    current = normalized_observation_page(st.session_state.get("observation_page"), 10**9)
    st.session_state["observation_page"] = current + delta


def select_observation_page():
    """Receive changes from the separately keyed page selector."""
    st.session_state["observation_page"] = st.session_state.get("observation_page_select", 1)


def render():
    st.set_page_config(page_title="Observation", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
    .stMainBlockContainer {padding-bottom: 1rem;}
    [data-testid="stExpander"] summary [data-testid="stMarkdownContainer"]
    [data-testid="stIconMaterial"] {
        font-size: 1.45rem;
        vertical-align: -0.2em;
        background: transparent;
        color: inherit;
    }
    [class*="st-key-obs-success-"] { --obs-status-color: #10b981; }
    [class*="st-key-obs-error-"] { --obs-status-color: #f43f5e; }
    [data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] span[style*="color"]:has([data-testid="stIconMaterial"]) {
        color: var(--obs-status-color, inherit) !important;
    }
    [data-testid="stExpander"] summary img {
        width: 1.35rem; height: 1.35rem; object-fit: contain;
        vertical-align: middle; background: transparent;
    }
    [data-testid="stExpander"] summary img[alt="conversation-static"],
    [data-testid="stExpander"] summary img[alt="parallel-2"],
    [data-testid="stExpander"] summary img[alt="parallel-3"],
    [data-testid="stExpander"] summary img[alt="loop-slot"],
    [data-testid="stExpander"] summary img[alt="loop-animated"],
    [data-testid="stExpander"] summary img[alt="loop-animated-fallback"] {
        min-width: 24px; max-width: 24px; width: 24px; height: 24px;
        display: inline-block;
    }
    [data-testid="stExpander"] summary img[alt="loop-animated-fallback"] {
        width: 45px; min-width: 45px; max-width: 45px;
    }
    @keyframes observation-loop-turn {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    [data-testid="stExpander"] summary img[alt="loop-animated"] {
        animation: observation-loop-turn 2.8s linear infinite;
        transform-origin: center;
    }
    @media (prefers-reduced-motion: reduce) {
        [data-testid="stExpander"] summary img[alt="loop-animated"] {
            animation: none;
        }
    }
    [data-testid="stExpander"] summary img[alt="openai"] {
        filter: drop-shadow(0 0 1px #ffffff);
    }
    /* The header and summary records share identical columns and padding. */
    :root { --obs-columns: 1.5rem 12rem 1.6rem 7rem 1.6rem 18rem 14rem; --obs-gap: 1.5rem; }
    .obs-column-header {
        box-sizing: border-box; padding: 0.5rem calc(0.75rem + 1px) 0.5rem calc(2.75rem + 1px);
        overflow-x: auto; font-weight: 600; color: inherit;
    }
    .obs-column-header > div,
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) {
        display: grid; grid-template-columns: var(--obs-columns); column-gap: var(--obs-gap);
        align-items: center; min-width: 64rem; width: 100%; margin: 0;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stExpander"] summary:has(img:is([alt^="loop-"],[alt="conversation-static"])) {
        padding: 0.75rem; overflow-x: auto;
    }
    [data-testid="stExpander"] summary:has(img:is([alt^="loop-"],[alt="conversation-static"])) > span {
        display: flex; gap: 0.75rem; width: 100%;
    }
    [data-testid="stExpander"] summary:has(img:is([alt^="loop-"],[alt="conversation-static"])) > span > span:first-child {
        flex: 0 0 1.25rem; width: 1.25rem;
    }
    [data-testid="stExpander"] summary:has(img:is([alt^="loop-"],[alt="conversation-static"])) > span > div { flex: 1; min-width: 0; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > span { grid-column: 1; grid-row: 1; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > code:first-of-type { grid-column: 2; grid-row: 1; }
    [data-testid="stExpander"] summary p > img:is([alt^="loop-"],[alt="conversation-static"]) { grid-column: 3; grid-row: 1; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > code:nth-of-type(2) { grid-column: 4; grid-row: 1; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > img:not([alt^="loop-"]):not([alt="conversation-static"]) { grid-column: 5; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > code:nth-of-type(n+3):not(:last-child) { grid-column: 6; white-space: normal; overflow-wrap: anywhere; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) > code:last-child { grid-column: 7; grid-row: 1; white-space: normal; }
    [data-testid="stExpander"] summary p:has(img:is([alt^="loop-"],[alt="conversation-static"])) code {
        background: transparent; color: inherit; padding: 0; font-family: inherit; font-size: inherit;
    }
    .st-key-obs-provider-filter img[alt="openai"],
    [class*="st-key-obs-model-option-"] img[alt="openai"] {
        filter: drop-shadow(0 0 1px #fff) drop-shadow(0 0 1px #fff);
    }
    [class*="st-key-obs-model-option-"] img {
        width: 1.25rem; height: 1.25rem; object-fit: contain;
        vertical-align: middle;
    }
    .st-key-obs-provider-filter img {
        width: 1.25rem; height: 1.25rem; object-fit: contain;
        vertical-align: middle;
    }
    .st-key-obs-source-filter, .st-key-obs-provider-filter {
        border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
        border-radius: 0.5rem;
        padding: 0.15rem 0.45rem;
    }
    .st-key-obs-source-filter [data-testid="stHorizontalBlock"],
    .st-key-obs-provider-filter [data-testid="stHorizontalBlock"] {
        gap: 0.35rem;
    }
    .st-key-obs-source-filter [data-testid="stColumn"]:first-child,
    .st-key-obs-provider-filter [data-testid="stColumn"]:first-child {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: max-content !important;
    }
    .st-key-obs-source-filter p, .st-key-obs-provider-filter p {
        margin-bottom: 0;
        white-space: nowrap;
    }
    .st-key-observation-toolbar h3 {
        margin: 0; padding: 0;
        font-size: 44px; font-weight: 700; line-height: 52.8px;
    }
    .st-key-observation-toolbar [data-testid="stHorizontalBlock"] {
        align-items: center;
    }
    </style>""", unsafe_allow_html=True)
    with st.container(key="observation-toolbar"):
        title_column, source_group, provider_group, refresh_column, test_column, view_column = st.columns([2.5, 1.8, 3.1, 1.3, 0.8, 3.5], vertical_alignment="center", gap="small")
    source_column = source_group
    provider_column = provider_group
    title_column.markdown("### Observation")
    if test_column.button("Test"):
        st.session_state.pop("observation_test_response", None)
        st.session_state["observation_test_open"] = True
    if st.session_state.get("observation_test_open"):
        test_dialog()
    source = source_column.selectbox("Quelle", ["live_usage", "Alle", "application", "chat", "evaluation"], label_visibility="collapsed",
                          format_func=lambda value: {"live_usage":"Classification & chat", "Alle": "Alle Quellen", "application": "Ticketanfragen", "chat": "Chat",
                                                      "evaluation": "Evaluationen"}[value])
    refresh_column.button("Aktualisieren", width="stretch")
    view = view_column.radio("Ansicht", ["Anfragen", "Modelle & Limits"], horizontal=True, label_visibility="collapsed")
    if view == "Modelle & Limits":
        model_overview()
        return
    # The selector comes from the active registry, not recorded historical
    # model names, and must remain visible even with an empty Observation DB.
    selected = render_active_model_filter(provider_column)
    # Saved Evaluation runs live in the separate Evaluation history database.
    # "All sources" must show them as well as chat/application observations.
    if source in ("Alle", "evaluation"):
        evaluation_result_summary()
    path = database_path()
    if not path.is_file():
        st.info("Noch keine Datenbank vorhanden. Starte zuerst den Observation-Dienst.")
        return
    try:
        rows = load_rows(path, source)
    except sqlite3.Error:
        st.error("Observation-Datenbank nicht lesbar oder noch nicht initialisiert.")
        return
    stage_labels = {"all":"All stages", "classification":"Ticket classification",
                    "parallel-test":"Paralleltest (LLM Configuration)",
                    "conversation-routing":"Conversation routing / greetings", "chat-response":"Chat responses",
                    "chat-legacy":"Older chat records (stage unknown)", "evaluation":"Dataset evaluation"}
    stage_filter = st.selectbox("LLM usage stage", list(stage_labels), format_func=stage_labels.get)
    if stage_filter != "all":
        rows = [row for row in rows if stage_of(row) == stage_filter]
    if not rows:
        st.info("No provider request traces for this selection. Historical Evaluation results are shown above when Evaluationen is selected; future requests will be recorded.")
        return
    # Historical rows are retained with their recorded identity. Only
    # operational model choices appear in the filter itself.
    if selected is not None:
        rows = [r for r in rows if (r["provider"], r["model"]) == selected]
    groups = {}
    for row in rows:
        try:
            metadata = json.loads(row.get("request_json") or "{}").get("_observation", {})
        except (ValueError, TypeError, AttributeError):
            metadata = {}
        key = metadata.get("ticket_id") or row.get("run_id") or row["id"]
        groups.setdefault(key, []).append(row)
    # Render only a small first page. Hundreds of nested Streamlit expanders
    # substantially delay the initial page and navigation transition.
    available_runs = len(groups)
    page_size = 20
    page_count = max(1, (available_runs + page_size - 1) // page_size)
    # A selectbox can restore a string (e.g. "1") from an older session.
    # Keep the numeric page separate from widget state; normalize on every rerun.
    page = normalized_observation_page(st.session_state.get("observation_page"), page_count)
    st.session_state["observation_page"] = page
    if page_count > 1:
        _, previous_col, page_col, next_col, _ = st.columns([3, 1.5, 2.3, 1.5, 3], vertical_alignment="center")
        previous_col.button("← Zurück", key="obs-prev-page", disabled=page == 1, width="stretch",
                            on_click=change_observation_page, args=(-1,))
        # Set before instantiating the widget so previous/next stays in sync.
        st.session_state["observation_page_select"] = page
        page_col.selectbox("Seite", range(1, page_count + 1),
                           format_func=lambda value: f"Seite {value} von {page_count}",
                           key="observation_page_select", label_visibility="collapsed",
                           on_change=select_observation_page)
        next_col.button("Weiter →", key="obs-next-page", disabled=page == page_count, width="stretch",
                        on_click=change_observation_page, args=(1,))
    groups = dict(list(groups.items())[(page - 1) * page_size:page * page_size])
    run_states = _evaluation_run_states(groups)
    rows = [row for group in groups.values() for row in group]
    pending = sum(not r["completed_at"] for r in rows)
    # A recovered classification may contain a failed attempt while the
    # overall customer request succeeded. Preserve the count, but don't
    # label the entire completed run as a failure.
    # Ticket-based UI group keys differ from transport run IDs.
    # Count recovered attempts by their unique observation request IDs.
    recovered_request_ids = {
        row["id"] for requests in groups.values()
        if fallback_summary(requests) is not None and _group_status(requests) == "success"
        for row in requests
    }
    failed = sum(r["error_json"] is not None and r["id"] not in recovered_request_ids
                 for r in rows)
    recovered = sum(r["error_json"] is not None and r["id"] in recovered_request_ids
                    for r in rows)
    summary_text = (f"{available_runs} Läufe insgesamt · Seite {page}/{page_count} · "
                    f"{len(rows)} Anfragen auf dieser Seite · {pending} ausstehend")
    if failed:
        summary_text += f" · {failed} fehlgeschlagene Anfragen"
    # Recovered errors are still shown in their detailed requests; showing
    # them as a generic failed-run banner would mislead the operator.
    st.caption(summary_text)
    st.html('<div class="obs-column-header"><div><span></span><span>Zeitstempel</span><span></span><span>Dauer</span><span></span><span>Modellname</span><span>Kosten</span></div></div>')
    for run_id, requests in groups.items():
        try:
            timestamp = datetime.fromisoformat(requests[0]["created_at"]).astimezone().strftime("%d.%m.%Y %H:%M:%S")
        except (ValueError, TypeError):
            timestamp = str(requests[0]["created_at"])
        # The newest run stays first, and its heading keeps the original time;
        # only numbered requests within each run go oldest -> newest.
        requests = sorted(requests, key=lambda row: (row["created_at"], row["id"]))
        final_status = run_states.get(run_id)
        fallback = fallback_summary(requests)
        # A confirmed fallback is encoded as the loop icon + red !, with no
        # extra text that can overflow the narrow icon column in Safari.
        label = (f"{status_icon(requests, final_status)} `{timestamp}` " + loop_marker(requests)
                 + f" `{run_duration(requests)}` " + provider_logos_markdown(requests)
                 + f" `{run_cost(requests)}`")
        with status_expander(label, requests, run_id, final_status):
            st.caption(f"Lauf-Kennung: {run_id}")
            if group_kind(requests) == "parallel":
                try:
                    info = json.loads(requests[0].get("request_json") or "{}").get("_observation", {})
                    parallel_count = info.get("concurrency", len(requests))
                except (ValueError, TypeError, AttributeError):
                    parallel_count = len(requests)
                completed = sum(row["completed_at"] is not None and row["error_json"] is None
                                for row in requests)
                st.caption(f"Echter LLM-Configuration-Paralleltest: {parallel_count} "
                           f"gleichzeitige Tickets · {completed}/{len(requests)} erfolgreich. "
                           "Kein Fallback und keine simulierte Phasenprojektion.")
            costs = [effective_cost(r) for r in requests]
            known = [cost for cost in costs if cost is not None]
            st.caption(f"Geschätzte Standardkosten: ${sum(known):.8f} · {len(known)}/{len(costs)} Anfragen mit Kostendaten" if known else "Kosten dieses Laufs unbekannt")
            # Streamlit executes all nested expander contents even while closed.
            # An Evaluation run can contain hundreds of requests; rendering all of
            # their JSON panels at once can freeze the browser or blank the page.
            selected_run = st.session_state.get("observation_detail_run")
            if st.button(
                "Details ausblenden" if selected_run == str(run_id)
                else f"{len(requests)} Anfragen anzeigen",
                key=f"obs-run-details-{run_id}",
            ):
                st.session_state["observation_detail_run"] = (
                    None if selected_run == str(run_id) else str(run_id)
                )
                st.rerun()
            if st.session_state.get("observation_detail_run") == str(run_id):
                request_page_size = 10
                request_page_count = max(1, (len(requests) + request_page_size - 1) // request_page_size)
                request_page = (st.selectbox(
                    "Anfrageseite", range(1, request_page_count + 1),
                    key=f"obs-request-page-{run_id}",
                    format_func=lambda value: f"Anfragen · Seite {value} von {request_page_count}",
                ) if request_page_count > 1 else 1)
                first_request = (request_page - 1) * request_page_size
                visible_requests = requests[first_request:first_request + request_page_size]
                st.caption(f"Anfragen {first_request + 1}–{first_request + len(visible_requests)} von {len(requests)}")
                _, content = st.columns([1, 30])
                with content:
                    for number, row in enumerate(visible_requests, first_request + 1):
                        try:
                            details = json.loads(row.get("request_json") or "{}").get("_observation", {})
                        except (TypeError, ValueError, AttributeError):
                            details = {}
                        locally_blocked = isinstance(details, dict) and details.get("test_blocked") is True
                        result_label = ((" · Gesperrt (Test; kein API-Aufruf)" if locally_blocked
                                         else " · Fehlgeschlagen" if row["error_json"] is not None
                                         else " · Erfolgreich" if row["completed_at"] else " · Ausstehend")
                                        if fallback else "")
                        with status_expander(f"{status_icon([row])} {number}. {row['provider']} · {display_model(row['provider'], row['model'])}{result_label}\u2003\u2003{run_duration([row])}\u2003\u2003{run_cost([row])}", [row], row["id"] + "-request"):
                            st.markdown("**" + stage_labels.get(stage_of(row), stage_of(row)) + "**")
                            st.caption(f"Quelle: {row['source']} · Kennung: {row['id']} · Start: {row['created_at']}")
                            if row["completed_at"]:
                                try:
                                    seconds = (datetime.fromisoformat(row["completed_at"]) -
                                               datetime.fromisoformat(row["created_at"])).total_seconds()
                                    st.caption(f"Dauer: {seconds:.2f} Sekunden")
                                except (TypeError, ValueError):
                                    st.caption("Dauer nicht verfügbar.")
                            show_metrics(json.loads(row["error_json"] or row["response_json"] or "{}"))
                            for title, field in (("Anfrage", "request_json"), ("Antwort", "response_json"), ("Fehler", "error_json")):
                                if row[field] is not None:
                                    st.markdown(f"**{title}**")
                                    try:
                                        st.json(json.loads(row[field]))
                                    except (TypeError, ValueError):
                                        st.text(row[field])

if __name__ == "__main__":
    render()
