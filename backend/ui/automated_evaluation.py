"""Small automated-test controls; all controls stay in the existing Evaluation sidebar."""
import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from backend.evaluation import sweep

from backend.evaluation.recovery_paths import CLOUD_STATUS as RECOVERY_FILE, LOCAL_STATUS as LOCAL_RECOVERY_FILE


def recovery_snapshot(sweep_id, path=RECOVERY_FILE):
    """Read the independent Mac recovery status; never modify its worker or DB."""
    if not sweep_id:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if (not isinstance(data, dict) or data.get("original_sweep_id") != sweep_id
            or not isinstance(data.get("tasks"), list)):
        return None
    return data


def recovery_summary(data):
    """Distinguish completed recovery tasks from an active retry, and stale data."""
    tasks = [item for item in data["tasks"] if isinstance(item, dict)]
    complete = sum(item.get("status") == "completed" for item in tasks)
    failed = sum(item.get("status") == "failed" for item in tasks)
    current = next((item for item in tasks if item.get("status") == "running"), None)
    status = data.get("status")
    stale = False
    if status == "running":
        try:
            changed = datetime.fromisoformat(data["updated_at"].replace("Z", "+00:00"))
            stale = changed.tzinfo is None or (datetime.now(timezone.utc) - changed).total_seconds() > 120
        except (KeyError, ValueError, TypeError):
            stale = True
    return {"tasks": tasks, "completed": complete, "failed": failed,
            "current": current, "status": status, "stale": stale}


def show_recovery(data):
    """A live, read-only view of retries outside the original sweep."""
    info = recovery_summary(data)
    active = info["status"] == "running" and not info["stale"]
    state_label = ("läuft" if active else "Status nicht aktuell" if info["stale"]
                   else "abgeschlossen" if info["status"] == "finished" else str(info["status"]))
    with st.expander(f"Separate Test-Wiederholungen (Mac) · {state_label}", expanded=active):
        st.caption("Eigenständiger Wiederholungslauf nach dem ursprünglichen Gesamttest. "
                   "Die Zahlen stammen aus dem separaten Recovery-Protokoll, "
                   "nicht aus dem ursprünglichen Testfortschritt.")
        total = len(info["tasks"])
        ended = info["completed"] + info["failed"]
        st.progress(ended / total if total else 0,
                    text=f"{ended}/{total} Wiederholungstests beendet · "
                         f"{info['completed']} erfolgreich · {info['failed']} fehlgeschlagen")
        current = info["current"]
        if current is not None:
            model = str(current.get("model", "Unbekannt"))
            version = str(current.get("prompt", "?"))
            mode = TEST_TYPES.get(current.get("mode"), str(current.get("mode", "?")))
            tickets = max(int(current.get("ticket_count") or {"smoke":45,"validation":180,"final":1800}.get(current.get("mode"),0)),0)
            done = min(max(int(current.get("completed_tickets") or 0),0),tickets)
            st.markdown(f"**Aktueller Wiederholungstest:** {model} · {version} · {mode}")
            if tickets:
                st.progress(done / tickets, text=f"{done}/{tickets} Tickets verarbeitet")
            st.caption(f"HTTP-Anfragen: {int(current.get('http_attempts') or 0)} · "
                       f"Wiederholungen: {int(current.get('retries') or 0)} · "
                       f"Fehler-Tickets: {int(current.get('error_tickets') or 0)}")
            if info["stale"]:
                st.caption("Die Statusdatei wurde länger nicht aktualisiert; laufender Prozess nicht bestätigt.")
        with st.expander("Alle Wiederholungstests", expanded=False):
            for item in info["tasks"]:
                st.caption(f"{item.get('model', '?')} · {item.get('prompt', '?')} · "
                           f"{item.get('mode', '?')} — {item.get('status', '?')} · "
                           f"{int(item.get('http_attempts') or 0)} HTTP-Anfragen · "
                           f"{int(item.get('retries') or 0)} Wiederholungen")

TEST_TYPES = {
    "smoke": "Smoke-Test — 45 Tickets",
    "validation": "Validierung — 180 Tickets",
    "final": "Endabnahme — 1.800 Tickets",
}


def show_live_local_recovery():
    """Compact live progress from real saved counts; no extra accordion.

    Keep the old 7 finished tests in the denominator and count only real
    completed tickets. This never launches, stops, or changes a test.
    """
    try:
        data = json.loads(LOCAL_RECOVERY_FILE.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return
    if data.get("status") not in ("running", "paused_conflict"):
        return
    entries = data.get("tasks")
    if not isinstance(entries, dict) or not entries:
        return
    tasks = [x for x in entries.values() if isinstance(x, dict)]
    current = next((x for x in tasks if x.get("status") == "running"), None)
    complete = [x for x in tasks if x.get("status") == "completed"]
    partial = [x for x in tasks if x.get("status") == "completed_with_errors"]
    total_tickets = sum(max(0, int(x.get("ticket_count") or 0)) for x in tasks)
    finished_tickets = sum(max(0, int(x.get("ticket_count") or 0)) for x in complete + partial)
    current_count = min(max(0, int(current.get("tickets_done") or 0)),
                        max(0, int(current.get("ticket_count") or 0))) if current else 0
    done_tickets = min(total_tickets, finished_tickets + current_count)
    st.markdown("**Local recovery progress**")
    st.progress(done_tickets / total_tickets if total_tickets else 0,
                text=(f"{done_tickets:,} / {total_tickets:,} tickets "
                      f"({100 * done_tickets / total_tickets:.1f}%)" if total_tickets
                      else "No tickets queued"))
    if total_tickets:
        st.caption(f"Processed: {done_tickets:,} / {total_tickets:,} tickets "
                   f"({100 * done_tickets / total_tickets:.1f}%)")
    pending = len(tasks) - len(complete) - len(partial)
    st.caption(f"{len(complete)} of {len(tasks)} tests successful · "
               f"{pending} not yet completed")
    if partial:
        st.caption(f"{len(partial)} tests completed with provider errors")
    if data.get("status") == "paused_conflict":
        st.warning("Local recovery paused because another evaluation was started.")
    elif current:
        method = str(current.get("method") or "Local model")
        model_labels = {"local-qwen3": "Qwen3 4B",
                        "local-phi4mini": "Phi-4 Mini",
                        "local-llama32": "Llama 3.2",
                        "local-gemma3": "Gemma 3"}
        family, _, prompt = method.rpartition("-v")
        model = model_labels.get(family, family.replace("local-", ""))
        mode = {"smoke": "Smoke", "validation": "Validation", "final": "Final"}.get(
            current.get("mode"), str(current.get("mode") or "Test"))
        ticket_count = max(0, int(current.get("ticket_count") or 0))
        st.progress(current_count / ticket_count if ticket_count else 0,
                    text=f"{model} V{prompt} · {mode}: {current_count:,}/{ticket_count:,} tickets "
                         f"({100 * current_count / ticket_count:.1f}%)" if ticket_count
                         else f"{model} V{prompt} · {mode}: preparing")
        if ticket_count:
            st.caption(f"Current: {model} V{prompt} · {mode} · "
                       f"{current_count:,} / {ticket_count:,} tickets "
                       f"({100 * current_count / ticket_count:.1f}%)")
        st.caption(f"Requests: {int(current.get('http_requests') or 0)} · "
                   f"Retries: {int(current.get('retries') or 0)} · "
                   f"Provider-error tickets: {int(current.get('provider_errors') or 0)}")


@st.fragment(run_every="3s")
def controls(*, batch):
    """Select only test types. Model catalog and V1–V3 are always included."""
    st.divider()
    current = sweep.snapshot()
    # The user's unwanted separate retry accordion stays removed.
    show_live_local_recovery()
    with st.expander("Automatischer Test aller Modelle", expanded=False):
        modes = st.multiselect(
            "Testarten auswählen",
            options=list(TEST_TYPES),
            default=["smoke"],
            format_func=lambda mode: TEST_TYPES[mode],
            key="automated_test_types",
            help="Select any combination, or all three. Every model and prompt version is included.",
        )
        tasks = sweep.plan(modes) if modes else []
        if tasks:
            st.caption(
                f"{len(tasks)} runs · all 8 models · V1, V2, V3 · "
                "one local, one OpenAI, one Gemini at a time. "
                "Cloud evaluations may incur API charges."
            )
        else:
            st.caption("Mindestens eine Testart auswählen.")

        active = bool(current and current["job"]["status"] in
                      ("queued", "running", "stopping"))
        automatic = active and current["job"]["kind"] == "automated"
        if automatic:
            job, records = current["job"], current["tasks"]
            if st.button("Gesamttest stoppen",
                         width="stretch",
                         disabled=job["status"] == "stopping",
                         key="automatic_test_toggle"):
                sweep.stop(job["id"])
                st.rerun()
            completed = sum(record["status"] in sweep.TERMINAL for record in records)
            st.progress(completed / len(records) if records else 1.0,
                        text=f"{completed}/{len(records)} runs completed")
            for provider in sweep.LANES:
                lane = [record for record in records if record["provider"] == provider]
                now_running = next((record for record in lane
                                    if record["status"] in ("running", "stopping")), None)
                label = {"local": "Local", "openai": "OpenAI",
                         "gemini": "Gemini"}[provider]
                count = sum(r["status"] in sweep.TERMINAL for r in lane)
                model_text = f" · {now_running['model']}" if now_running else ""
                st.caption(f"{label}: {count}/{len(lane)}{model_text}")
            if st.checkbox("Einzelnen Test stoppen", key="auto_one_stop_options"):
                available = [record for record in records
                             if record["status"] in ("queued", "running", "stopping")]
                if available:
                    chosen = st.selectbox(
                        "Modell / Prompt / Testart",
                        available,
                        format_func=lambda r:
                            f"{r['model']} · {r['prompt']} · {TEST_TYPES[r['mode']]}",
                        key="auto_stop_specific_choice",
                    )
                    if st.button("Ausgewählten Test stoppen", key="auto_stop_selected"):
                        sweep.stop_task(job["id"], chosen["id"])
                        st.rerun()
        else:
            if st.button("Gesamttest starten",
                         width="stretch", key="automatic_test_toggle",
                         disabled=not tasks or active):
                try:
                    sweep.create(tuple(modes), batch=batch)
                except (RuntimeError, ValueError, OSError) as exc:
                    st.error(f"Start failed: {type(exc).__name__}")
                else:
                    st.rerun()
            if active:
                st.caption("Zuerst die laufende Einzelevaluation stoppen.")
            elif current and current["job"]["kind"] == "automated":
                job, records = current["job"], current["tasks"]
                completed = sum(r["status"] in sweep.TERMINAL for r in records)
                st.caption(f"Previous run: {completed}/{len(records)} · {job['status']}")
