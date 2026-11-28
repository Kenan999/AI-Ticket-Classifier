"""Persistent evaluation history, independent of latest CSV exports.

Keep failed original runs and later recovery attempts visible as separate rows.
"""
import builtins
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from backend.evaluation import history


_ERROR_TYPES = {
    name for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
} | {"RuntimeBusy", "HTTPError", "URLError"}

_DIAGNOSTIC_STAGES = {
    "parse_request", "queue", "load_runtime", "validate_request", "load_model",
    "tokenize", "generate", "inference",
}


def _request_diagnostic(request):
    for field in ("response_json", "error_json"):
        try:
            payload = json.loads(request.get(field) or "null")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        diagnostic = payload.get("diagnostic", payload if field == "error_json" else None)
        if not isinstance(diagnostic, dict):
            continue
        error_type = diagnostic.get("error_type") or diagnostic.get("type")
        stage = diagnostic.get("stage")
        safe_type = error_type if isinstance(error_type, str) and error_type in _ERROR_TYPES else None
        safe_stage = stage if isinstance(stage, str) and stage in _DIAGNOSTIC_STAGES else None
        if safe_type or safe_stage:
            return safe_type or "Unknown error type", safe_stage or "unknown stage"
    return None


def history_rows(records):
    """Read-only display of archived runs; never alter or merge their statuses."""
    from backend.evaluation.evaluate import PROVIDERS
    rows = []
    for run in records:
        method = run["method"]
        model = run.get("model") or PROVIDERS.get(method, {}).get("model") or method
        started = run.get("started_at")
        try:
            date = datetime.fromisoformat(started.replace("Z", "+00:00"))
            started = date.astimezone(ZoneInfo("Europe/Berlin")).strftime("%d.%m.%Y %H:%M:%S")
        except (ValueError, AttributeError, TypeError):
            pass
        rows.append({
            "Started (Berlin)": started,
            "Model": model,
            "Prompt": run.get("prompt_version") or "—",
            "Test": run.get("mode") or "legacy",
            "Status": run["status"],
            "Saved tickets": run["saved_results"],
            "Expected tickets": run.get("ticket_count"),
            "Run ID": run["id"],
        })
    return rows


def render():
    records = history.runs()
    if not records:
        return
    local = [r for r in records if r.get("method", "").startswith("local-")]
    failed = sum(r["status"] in ("failed", "completed_with_errors", "interrupted")
                 for r in local)
    succeeded = sum(r["status"] == "completed" for r in local)
    with st.expander(
        f"Evaluation history — original failures and retries ({succeeded} successful, {failed} failed local runs)",
        expanded=False,
    ):
        st.caption(
            "Every run is retained separately. Recovery never removes the original failure. "
            "A successful retry appears as another completed run with its own timestamp and results. "
            "Times are shown in Berlin local time."
        )
        local_only = st.checkbox("Show local models only", value=bool(local), key="evaluation_history_local_only")
        visible = local if local_only else records
        if not visible:
            st.info("No matching evaluation history.")
            return
        st.dataframe(history_rows(visible), width="stretch", hide_index=True, height=330)

        options = {r["id"]: r for r in visible}
        selected = st.selectbox(
            "Inspect an individual run",
            list(options),
            format_func=lambda k: (
                f'{options[k]["started_at"]} · {options[k]["method"]} · '
                f'{options[k]["mode"] or "legacy"} · {options[k]["status"]} · {k[:8]}'
            ),
            key="evaluation_history_run",
        )
        data = history.detail(selected)
        run = data["run"]
        if run is None:
            st.error("Selected run no longer exists.")
            return
        st.write(f'Saved results: {len(data["results"])} / {run["ticket_count"]}')
        if run["status"] == "running":
            st.caption("This run has not recorded completion yet.")
        run_error = run["error"]
        if run_error:
            st.error(f"Run failure: {run_error}" if run_error in _ERROR_TYPES else "Run failure recorded.")
        requests = data["requests"]
        diagnostics = dict.fromkeys(_request_diagnostic(request) for request in requests)
        for diagnostic in diagnostics:
            if diagnostic:
                error_type, stage = diagnostic
                st.error(f"Provider request failed: {error_type} ({stage})")
        with st.container(border=True):
            st.markdown("**Configuration recorded for this run**")
            st.json(json.loads(run["config_json"]))
        with st.container(border=True):
            st.markdown("**Ticket predictions and errors**")
            if data["results"]:
                st.dataframe(data["results"], width="stretch", hide_index=True)
            else:
                st.info("No finished ticket predictions were recorded.")

        if requests:
            request_index = st.selectbox(
                "Inspect provider request and response",
                list(range(len(requests))),
                format_func=lambda i: (
                    f'Request {i+1} · {requests[i]["provider"]} · '
                    f'{requests[i]["model"]} · '
                    f'{"error" if requests[i]["error_json"] else "response"}'
                ),
                key="evaluation_history_request",
            )
            request = requests[request_index]
            for field, label in [
                ("request_json", "Request and parameters"),
                ("response_json", "Model response"),
                ("error_json", "Error"),
            ]:
                if request[field]:
                    with st.container(border=True):
                        st.markdown("**" + label + "**")
                        try:
                            st.json(json.loads(request[field]))
                        except (TypeError, ValueError):
                            st.text(str(request[field])[:2000])
        else:
            st.caption("No provider request payloads are available for this run.")
        st.download_button(
            "Download this run (JSON)",
            history.encode(data),
            file_name="evaluation-" + selected + ".json",
            mime="application/json",
            key="download_evaluation_history",
        )
