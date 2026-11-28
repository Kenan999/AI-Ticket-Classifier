"""Streamlit-Dashboard fuer die Evaluation.

Zeigt Accuracy, Macro-F1, die Werte je Label und die
Fehlklassifikationen - fuer den links gewaehlten Modus (Rauchtest,
Prompt-Validierung, Endabnahme) und das gewaehlte Verfahren. Gelesen
wird die passende Datei aus results/evaluation/, zum Beispiel
01_smoke_v0.csv.

Die Kennzahlen werden mit den Funktionen aus evaluation/evaluate.py
berechnet, damit Dashboard und Konsole immer dieselben Werte zeigen.

Starten aus dem Projekt-Root:
    (cd backend && python -m streamlit run evaluation/dashboard.py)
"""

import difflib
import re
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Streamlit startet diese Datei direkt, deshalb kennt Python den
# Projekt-Root nicht automatisch. Ohne diese Zeile schlaegt der Import
# von evaluation.evaluate fehl.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.evaluation.evaluate import (  # noqa: E402
    GEMINI,
    MODES,
    PROVIDERS,
    SAMPLE_SEED,
    accuracy,
    load_mode_tickets,
    macro_f1,
    misclassifications,
    mode_number,
    per_category_scores,
    results_path,
    run_evaluation,
    save_results,
)
from backend.evaluation.view_models import (  # noqa: E402
    align_matrices as align_matrices,
    confusion_matrix,
    for_display,
)


# Farben aus der geprueften Standardpalette. Reihenfolge ist fest:
# Precision blau, Recall orange, F1 aqua.
COLOR_PRECISION = "#2a78d6"
COLOR_RECALL = "#eb6834"
COLOR_F1 = "#1baf7a"

# Versionsvergleich: Blau und Orange statt Blau und Violett, weil
# Blau/Violett im Farbtest fuer Rot-Gruen-Schwaeche durchfaellt.
COLOR_ACCURACY = "#2a78d6"
COLOR_MACRO_F1 = "#eb6834"

# Zielwerte. Vorlaeufig gesetzt - hier aendern, wenn das Team andere
# Ziele beschliesst. Sie werden als Linie im Diagramm und als Abstand
# auf den KPI-Karten angezeigt.
TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.85

# Die Tabelle zeigt nur gemessene Kennzahlen. Versionierte Methoden
# werden aus derselben Liste wie die Auswahl in der Seitenleiste erzeugt.
VERSIONS = [
    *(
        {
            "key": key,
            "short": method["label"],
            "provider": key,
            "tint": "#fdf0ea" if method["provider"] == GEMINI else "#f0eefc",
            "ink": "#a8451c" if method["provider"] == GEMINI else "#5541a6",
            "approach": "Versionierter System-Prompt",
            "prompt": "Prompt-Text in backend/llms/prompts.py.",
        }
        for key, method in PROVIDERS.items()
        if key != GEMINI and "provider" in method
    ),
]

def evaluation_models(environment=None):
    """Active runtime models for new tests; historical results remain readable."""
    from backend.llms.classification_selection import selected_options
    from backend.evaluation.evaluate import cloud_method_id
    from backend.llms.registry import default_model
    models = []
    for entry in selected_options():
        provider, model = entry["provider"], entry["model"]
        if provider == "local":
            alias = "local-" + entry["local_model"]
            available = bool(entry["installed"])
        else:
            alias = (provider if model == default_model(provider)
                     else cloud_method_id(provider, model))
            available = True
        models.append({"id":alias, "model":model,
                       "label":entry["label"], "available":available})
    return models

def configured_versions():
    versions = []
    for item in evaluation_models():
        for prompt in ("V1", "V2", "V3"):
            key = item["id"] + "-" + prompt.lower()
            versions.append({"key": key, "provider": key,
                "model": item["model"], "short": item["model"] + " · " + prompt,
                "tint": "#fdf0ea" if item["id"] == "gemini" else "#f0eefc",
                "ink": "#a8451c" if item["id"] == "gemini" else "#5541a6",
                "approach": "Versionierter System-Prompt", "prompt": ""})
    return versions



def comparison_versions():
    """All registered LLMs for the existing V1/V2/V3 tables only.

    Active-model selection in the sidebar deliberately remains unchanged.
    """
    from backend.llm_usage_comparison.simulator import available_models
    from backend.evaluation.evaluate import cloud_method_id
    from backend.llms.registry import default_model

    versions = []
    active = {item["key"]: item for item in configured_versions()}
    for item in available_models(include_archived=True):
        engine, model = item["provider"], item["model"]
        if engine == "local":
            alias = "local-" + item["key"]
        else:
            alias = (engine if model == default_model(engine)
                     else cloud_method_id(engine, model))
        for prompt in ("V1", "V2", "V3"):
            key = f"{alias}-{prompt.lower()}"
            details = PROVIDERS.get(key, {})
            if (details.get("provider") != engine
                    or details.get("model") != model
                    or details.get("prompt_version") != prompt):
                continue
            versions.append(active.get(key) or {
                "key": key,
                "provider": key,
                "model": model,
                "short": model + " · " + prompt,
                "tint": "#fdf0ea" if engine == GEMINI else "#f0eefc",
                "ink": "#a8451c" if engine == GEMINI else "#5541a6",
                "approach": "Versionierter System-Prompt",
                "prompt": "",
            })
    return versions


def archived_comparison_metrics(mode, versions):
    """Read validated archive CSVs for original comparison tables; never write.

    Only exact registered (provider, model, prompt, dataset) matches qualify.
    Incomplete and unverified CSVs never appear as measured results.
    """
    from backend.llm_usage_comparison.historical_evaluations import (
        ROOT as ARCHIVE_ROOT, TESTS, load_runs,
    )
    from backend.llm_usage_comparison.simulator import available_models

    if mode not in TESTS:
        return {}
    runs, _issues = load_runs(models=available_models(include_archived=True))
    keys = {}
    for version in versions:
        method = PROVIDERS.get(version["key"], {})
        keys[(method.get("provider"), version["model"],
              method.get("prompt_version"))] = version["key"]
    measured = {}
    for record in runs:
        if record["mode"] != mode:
            continue
        key = keys.get((record["provider"], record["model"], record["prompt"]))
        if not key:
            continue
        path = ARCHIVE_ROOT / mode / record["source"]
        results = load_results(path)
        if (len(results) != TESTS[mode]
                or not compatible_results(key, results)
                or any(row.get("error") for row in results)):
            continue
        share, macro = accuracy(results), macro_f1(results)
        if (abs(share - record["accuracy"]) > 1e-8
                or abs(macro - record["macro_f1"]) > 1e-8):
            continue
        measured[key] = {
            "results": results,
            "scores": per_category_scores(results),
            "accuracy": share,
            "macro_f1": macro,
        }
    return measured


def compatible_results(provider, rows):
    """Never display another prompt or local model under the selected method."""
    method = PROVIDERS[provider]
    version = method.get("prompt_version")
    model = method.get("model")
    for row in rows:
        recorded_version = row.get("prompt_version")
        if isinstance(recorded_version, str) and recorded_version and recorded_version != version:
            return False
        if model and display_model(row.get("model_version")) != model:
            return False
    return True


TABLE_STYLE = """
<style>
.ev-table-scroll { width: 100%; overflow-x: auto; padding-bottom: 0.7rem; }
.ev-table th.ev-group { border-left: 8px solid var(--background-color, Canvas); padding: 0.8rem; overflow-wrap: anywhere; }
.ev-table th.ev-group.ev-selected-model {
    box-shadow: inset 0 0 0 3px #2563eb;
    border-radius: 6px 6px 0 0;
}
.ev-table thead tr:nth-child(2) th:nth-child(3n+2),
.ev-table tbody tr:not(.ev-summary) td:nth-child(3n+2),
.ev-table .ev-summary td:not(:first-child) { border-left: 8px solid var(--background-color, Canvas); }
.ev-table tbody tr:nth-child(even):not(.ev-summary) { background: rgba(128,128,128,0.06); }
.ev-table tbody tr:hover { background: rgba(128,128,128,0.12); }
.ev-table .ev-name, .ev-table .ev-corner { position: sticky; left: 0; z-index: 1; background: var(--background-color, Canvas); }
.ev-table {
    width: 100%;
    table-layout: fixed;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.86rem;
    font-variant-numeric: tabular-nums;
}
.ev-table th, .ev-table td {
    padding: 0.42rem 0.5rem;
    text-align: center;
    border-bottom: 1px solid rgba(128, 128, 128, 0.18);
}
.ev-group {
    font-weight: 600;
    border-radius: 6px 6px 0 0;
    letter-spacing: 0.01em;
}
.ev-table .ev-sub { font-weight: 600; opacity: 1; color: #293548; font-size: 0.78rem; }
.ev-corner { background: transparent; }
.ev-name { text-align: left; font-weight: 500; white-space: nowrap; }
.ev-value { opacity: 0.85; }
.ev-strong { font-weight: 700; opacity: 1; }
.ev-empty { opacity: 0.35; }
.ev-table .ev-total { font-weight: 700; color: #293548; opacity: 1; }
.ev-summary td { border-top: 2px solid rgba(128, 128, 128, 0.35); }
</style>
"""

# Statusfarben, nur mit Text daneben verwenden, nie Farbe allein.
COLOR_GOOD = "#0ca30c"
COLOR_WARNING = "#fab219"
COLOR_CRITICAL = "#d03b3b"

HELP_ACCURACY = (
    "Anteil richtig einsortierter Tickets. "
    "Wert zwischen 0 und 1, Bestwert 1.00."
)
HELP_MACRO_F1 = (
    "Mittelwert der F1-Werte aller Kategorien. Strenger als Accuracy, "
    "weil kleine Kategorien genauso zaehlen wie grosse."
)
HELP_TICKETS = "Anzahl der ausgewerteten Test-Tickets."
HELP_ERRORS = (
    "Tickets, bei denen die Vorhersage nicht zur Ground Truth passt."
)

BACKLOG = """
Bewusst noch offen – hier gesammelt, damit nichts verloren geht:

- **Automatisierungsquote** – Anteil der Tickets, die der Klassifikator
  allein erledigen kann, gegenüber denen, die an einen Menschen gehen.
  Das Backend hat dafür schon eine Schwelle (`REVIEW_THRESHOLD = 0.75`).
  Das ist die eigentliche Management-Kennzahl.
- **Klartext-Fazit** – ein Satz statt einer Tabelle, zum Beispiel
  "V3 ist besser als V2, Hauptschwäche bleibt REFUND".
- **Kosten pro Durchlauf** – bei Gemini: wie viel kostet eine Messung?
- **Getrennte Ansichten** – eine kompakte Management-Sicht und eine
  ausführliche Entwickler-Sicht auf derselben Seite.
"""

METRIC_EXPLANATIONS = """
- **Accuracy** – Anteil richtig einsortierter Tickets. 1.00 = alle richtig.
- **Precision** – Wenn der Klassifikator "Shipping" sagt: wie oft stimmt
  das wirklich? Niedrig heisst: er steckt zu viel in diese Kategorie.
- **Recall** – Von allen echten Shipping-Tickets: wie viele hat er
  gefunden? Niedrig heisst: er übersieht Tickets dieser Kategorie.
- **F1** – Mischwert aus Precision und Recall. Bestwert 1.00.
- **Macro-F1** – Mittelwert der F1-Werte aller Kategorien.

Alle Werte liegen zwischen 0 und 1. Prozent wäre bei F1 irreführend,
weil es kein "x von 100 richtig" bedeutet.
"""


def last_run(path):
    """Zeitpunkt des letzten Laufs, aus dem Dateidatum der CSV."""
    if not path.is_file():
        return None
    stamp = datetime.fromtimestamp(path.stat().st_mtime)
    return stamp.strftime("%d.%m.%Y um %H:%M Uhr")


def load_results(path):
    """Liest die CSV und baut die Ergebnisliste wieder auf.

    "correct" wird neu aus expected und predicted bestimmt, damit das
    Dashboard nicht davon abhaengt, wie die CSV True/False einliest.
    """
    frame = pd.read_csv(path)
    results = []
    for row in frame.to_dict(orient="records"):
        error = row.get("error")
        results.append({
            "text": row["text"],
            "expected": row["expected"],
            "predicted": row["predicted"],
            "confidence": row["confidence"],
            "model_version": row["model_version"],
            "prompt_version": row.get("prompt_version"),
            "correct": row["expected"] == row["predicted"],
            "error": error if isinstance(error, str) else "",
        })
    return results


@st.cache_data(show_spinner=False)
def rows_per_label(mode):
    """Wie viele Tickets ein Modus je Kategorie misst.

    Bei "alle" steht die Zahl nicht in MODES, sie wird aus der Datei
    gezaehlt. So stimmt sie auch, wenn sich der Datensatz aendert.
    """
    per_label = MODES[mode]["per_label"]
    if per_label is not None:
        return per_label
    _, info = load_mode_tickets(mode)
    labels = len(info["labels"]) or 1
    return info["tickets"] // labels


def mode_label(mode):
    """Erste Zeile eines Modus: Nummer, Name und Umfang."""
    settings = MODES[mode]
    amount = rows_per_label(mode)
    return (
        f"{mode_number(mode)}. {settings['label']} "
        f"({amount} pro Kategorie)"
    )


def mode_caption(mode):
    """Zweite Zeile: Quelldatei, klein, grau und kursiv."""
    return f"*{MODES[mode]['file']}*"


def missing_prompt_message(provider):
    from backend.llms.prompts import PROMPTS
    method = PROVIDERS[provider]
    version = method["prompt_version"]
    template = PROMPTS.get(version, "")
    if isinstance(template, str) and template.strip():
        return None
    return f"Bitte zuerst den Prompt für {version} in backend/llms/prompts.py eintragen. Danach kann diese Version ausgewertet werden."


def _show_test_request_progress(current):
    """Show just three live request counters below the existing sidebar button."""
    task = current["tasks"][0]
    total = max(int(task["ticket_count"]), 1)
    done = min(max(int(task["completed_count"]), 0), total)
    st.progress(done / total, text=f"Evaluation: {done}/{total} Tickets verarbeitet")
    counts = current.get("request_tallies") or {}
    st.markdown(
        f":green[✓ Erfolgreiche Anfragen: {int(counts.get('success', 0))}"
        f" (davon nach Fehler: {int(counts.get('recovered', 0))})]"
    )
    st.markdown(
        f":red[✕ Fehlversuche: {int(counts.get('failed_attempts', 0))}"
        f" (endgültig fehlgeschlagene Anfragen: {int(counts.get('failed', 0))})]"
    )
    st.markdown(f":blue[↻ Wiederholungen: {int(task['retry_count'])}]")


@st.fragment(run_every="3s")
def single_test_button(provider, mode, *, batch, enabled):
    """Keep the original sidebar button; switch its label to Stop while running."""
    from backend.evaluation import sweep
    current = sweep.snapshot()
    active = bool(current and current["job"]["status"] in
                  ("queued", "running", "stopping"))
    job = current["job"] if active else None

    if job and job["kind"] == "single":
        task = current["tasks"][0]
        pending_stop = job["status"] == "stopping"
        if st.button("Evaluation stoppen" if not pending_stop else "Evaluation wird gestoppt…",
                     width="stretch", key="single_eval_toggle",
                     disabled=pending_stop):
            sweep.stop(job["id"])
            st.rerun()
        st.caption(f"{task['model']} · {task['prompt']} · {task['mode']} ({task['status']})")
        _show_test_request_progress(current)
    else:
        if st.button("Evaluation neu ausführen", width="stretch",
                     key="single_eval_toggle", disabled=not enabled or active):
            try:
                sweep.create(modes=(mode,), batch=batch, methods=(provider,))
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Evaluation konnte nicht gestartet werden: {type(exc).__name__}")
            else:
                st.rerun()
        if job and job["kind"] != "single":
            st.caption("Automatischer Gesamttest läuft bereits.")
        elif current and current["job"]["kind"] == "single":
            task = current["tasks"][0]
            if task["method"] == provider and task["mode"] == mode and bool(current["job"]["batch"]) == batch:
                # Keep the last run's outcome visible after Stop changes back to Start.
                _show_test_request_progress(current)


def render_sidebar():
    """Choose test dataset, prompt version, then classification method."""
    with st.sidebar:
        st.header("Steuerung")
        mode = st.radio(
            "1. Test und Datensatz", options=list(MODES),
            format_func=lambda key: {
                "smoke": "Smoke-Test · 45 Tickets",
                "validation": "Prompt-Validierung · 180 Tickets",
                "final": "Endabnahme · 1.800 Tickets",
            }[key],
        )
        dataset_error = None
        try:
            _, info = load_mode_tickets(mode)
            st.info(f"Dieser Datensatz wird verwendet: {MODES[mode]['file']} — {info['tickets']} Tickets.")
            st.caption("Feste Stichprobe für vergleichbare Ergebnisse." if mode != "final" else "Unabhängige Testdaten für die Endabnahme.")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            dataset_error = str(exc)
            st.error(dataset_error)
        prompt_controls = st.container()
        from backend.evaluation.evaluate import load_env, DEFAULT_MODEL, DEFAULT_OPENAI_MODEL
        model_env = load_env()
        configured = evaluation_models(model_env)
        active_models = {item["id"]: item["model"] for item in configured}
        availability = {item["id"]: item["available"] for item in configured}
        engine = st.selectbox(
            "3. Modell / Verfahren", options=list(active_models),
            format_func=lambda key: active_models[key],
            help="Gemini und OpenAI benötigen einen API-Key. Lokale Modelle werden nur für diesen Test gewählt.",
        )
        with prompt_controls:
            version = st.selectbox(
                "2. Prompt-Version", options=["V1", "V2", "V3"],
                index=2,
                disabled=False,
                help="Versionen ohne konfigurierten Prompt bleiben gesperrt.",
            )
        provider = f"{engine}-{version.lower()}"
        st.info(f"Modell für neue Tests: {active_models[engine]}")
        if not availability[engine]:
            st.warning("Dieses lokale Modell ist noch nicht vollständig installiert.")
        st.checkbox("Tickets gemeinsam senden (Batch)", value=True,
                    key="batch_evaluation", disabled=False)
        if st.session_state.get("batch_evaluation", True):
            st.caption("Batch-Limits: evaluation/config.py. Automatische Gruppengröße nach Textlänge und Token-Budget; kein festes 20-Ticket-Limit. Alte Einzel-Ergebnisse: Batch ausschalten.")
            if active_models[engine] == "gemini-3.1-flash-lite":
                st.caption("Gemini 3.1: höchstens 5 Tickets pro Anfrage, um große Batch-Fehler zu begrenzen. HTTP 503 des Anbieters ist dadurch nicht ausgeschlossen.")
        supported = provider in PROVIDERS
        prompt_missing = (missing_prompt_message(provider) if supported else
                          "Dieses Modell ist konfiguriert, hat aber noch keinen Evaluation-Adapter. Keine Ergebnisse verfügbar.")
        if prompt_missing:
            st.info(prompt_missing)

        single_test_button(
            provider, mode, batch=st.session_state.get("batch_evaluation", True),
            enabled=not (prompt_missing or dataset_error or not availability[engine]),
        )
        from backend.ui.automated_evaluation import controls as automated_test_controls
        automated_test_controls(batch=st.session_state.get("batch_evaluation", True))

        st.divider()
        st.caption("Ergebnisdatei")
        if supported:
            st.code(results_path(provider, mode, batch=st.session_state.get("batch_evaluation", True)).name, language=None)
        return provider, mode, prompt_missing


def render_header(results, provider, path, mode=None):
    """Titel, gewaehltes Verfahren und Hinweis zur Datenquelle."""
    title, badge = st.columns([4, 2], vertical_alignment="center")
    title.title("Ticket-Klassifikator – Evaluation")
    models = sorted({display_model(row.get("model_version")) for row in results})
    badge.success(" · ".join(models))
    st.caption("Prompt: " + str(PROVIDERS[provider].get("prompt_version", "—")))
    stamp = last_run(path)
    if stamp:
        st.caption(
            f"Letzte Messung: {stamp}"
        )
    render_data_note(results, mode)


def render_data_note(results, mode):
    """Hinweis, woher die gemessenen Tickets kommen.

    Je Modus ein anderer Text, dazu die Quelldatei, der Umfang und die
    Labels, die der Klassifikator gar nicht treffen kann.
    """
    settings = MODES[mode]
    try:
        _, info = load_mode_tickets(mode)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    source = f"`{info['file']}` ({info['rows_in_file']} Zeilen)"
    if settings["per_label"] is None:
        drawn = "alle Tickets der messbaren Labels"
    else:
        drawn = (
            f"{settings['per_label']} pro Label, Seed {info['seed']} – "
            "jeder Lauf zieht dieselbe Stichprobe"
        )

    labels = f"alle {len(info['labels'])} Labels des Datensatzes"
    if mode == "smoke":
        st.info(
            f"**Rauchtest mit {len(results)} echten Tickets** aus "
            f"{source}, {labels}. {drawn.capitalize()}. Gedacht zum "
            "Prüfen, ob die Messung läuft – zu klein für belastbare "
            "Aussagen.",
            icon="🔎",
        )
    elif mode == "final":
        st.success(
            f"**Endabnahme mit {len(results)} Tickets** aus {source}, "
            f"{labels} – unabhängige Testdaten. "
            f"{drawn.capitalize()}.",
            icon="✅",
        )
    else:
        st.info(
            f"**{len(results)} echte Tickets** aus {source}, "
            f"{labels}. {drawn}.",
            icon="📊",
        )

    if info["labels_unreachable"]:
        st.warning(
            "**Unerreichbar: "
            f"{', '.join(info['labels_unreachable'])}** – für diese "
            "Labels hat der Klassifikator keine Kategorie, er kann sie "
            "also nie treffen. Sie werden mitgemessen und zählen als "
            "falsch. Das drückt Accuracy und Macro-F1 und ist genau "
            "die Lücke, die Kenans Ticket schließt.",
            icon="⚠️",
        )


def render_kpis(results):
    """Vier KPI-Karten mit Erklaerung als Tooltip."""
    correct = sum(1 for result in results if result["correct"])
    errors = len(results) - correct
    share = accuracy(results)
    macro = macro_f1(results)

    first, second, third, fourth = st.columns(4)
    with first:
        st.metric("Tickets", len(results), help=HELP_TICKETS)
    with second:
        st.metric(
            "Accuracy",
            f"{share:.2f}",
            delta=f"{share - TARGET_ACCURACY:+.2f} ggü. Ziel",
            help=HELP_ACCURACY,
        )
        st.progress(share)
        st.caption(f"Ziel: {TARGET_ACCURACY:.2f}")
    with third:
        st.metric(
            "Macro-F1",
            f"{macro:.2f}",
            delta=f"{macro - TARGET_MACRO_F1:+.2f} ggü. Ziel",
            help=HELP_MACRO_F1,
        )
        st.progress(macro)
        st.caption(f"Ziel: {TARGET_MACRO_F1:.2f}")
    with fourth:
        st.metric(
            "Fehlklassifikationen",
            errors,
            delta=None if errors == 0 else f"-{errors}",
            delta_color="inverse",
            help=HELP_ERRORS,
        )

    st.caption(f"{correct} von {len(results)} Tickets richtig einsortiert.")

    provider_errors = sum(bool(result.get("error")) for result in results)
    if provider_errors:
        st.warning(
            f"{provider_errors} Tickets ohne Klassifikation wegen Providerfehlern. "
            "Diese Tickets zählen in den Kennzahlen als falsch."
        )

    with st.expander("Was bedeuten diese Kennzahlen?"):
        st.markdown(METRIC_EXPLANATIONS)


MATRIX_RAMPS = {
    "correct": ((232, 245, 236), (34, 120, 74)),
    "wrong": ((253, 235, 235), (178, 45, 45)),
}
MATRIX_TEXT = "#111827"
MATRIX_FAILED_TEXT = "rgb(178, 45, 45)"
FAILED_COLUMN = "[FEHLER]"


def matrix_color(kind, share):
    """CSS fuer eine Zelle, Staerke nach Anteil zwischen 0 und 1.

    Der Startwert 0.15 sorgt dafuer, dass auch ein einzelnes Ticket
    sichtbar bleibt. Die Textfarbe wird mitgesetzt, damit die Zahl in
    hellem wie dunklem Streamlit-Design lesbar bleibt.
    """
    light, strong = MATRIX_RAMPS[kind]
    weight = 0.15 + 0.85 * min(max(share, 0.0), 1.0)
    red, green, blue = (
        round(start + (end - start) * weight)
        for start, end in zip(light, strong)
    )
    return (f"background-color: rgb({red}, {green}, {blue}); "
            f"color: {MATRIX_TEXT};")


def matrix_styles(frame):
    """Hintergrundfarben fuer die Confusion-Matrix.

    Gruen auf der Diagonale (richtig), rot daneben (verwechselt),
    roter Text ohne Hintergrund in der Spalte [FEHLER] - eine
    gescheiterte Anfrage ist keine Fehlklassifikation. Nullen bleiben
    ohne Farbe. Die Staerke ist der
    Anteil an der Zeilensumme, damit die Matrix in allen drei Modi
    gleich aussieht. Zahlen und Aufbau der Tabelle bleiben unberuehrt.
    """
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for label in frame.index:
        total = frame.loc[label].sum()
        if not total:
            continue
        for column in frame.columns:
            count = frame.loc[label, column]
            if not count:
                continue
            if column == FAILED_COLUMN:
                styles.loc[label, column] = (
                    f"color: {MATRIX_FAILED_TEXT}; font-weight: 600;"
                )
                continue
            kind = "correct" if column == label else "wrong"
            styles.loc[label, column] = matrix_color(
                kind, count / total,
            )
    return styles


def version_metrics(version, mode=None, sources=None):
    """Kennzahlen einer Version fuer die gewaehlte Datenquelle.

    Der Pfad wird hier aus Verfahren und Modus gebildet, damit die
    Tabelle immer dieselbe Datenquelle zeigt wie der Rest der Seite.
    Eine Version ohne Ergebnisdatei liefert bewusst None. Es werden
    niemals Platzhalterzahlen erfunden.
    """
    provider = version["provider"]
    if provider not in PROVIDERS or missing_prompt_message(provider):
        return None
    # This rollback preview imports only a compact result for each prompt.
    # Keep the original tables, and do not fill other model columns with
    # unverified / unrelated observations.
    from backend.evaluation.rollback_reference import has_mode, metric
    if has_mode(mode):
        sample = metric(mode, provider)
        if sample is None:
            return None
        return {
            "results": [],  # Individual ticket records were deliberately not imported.
            "scores": sample["scores"],
            "accuracy": sample["accuracy"],
            "macro_f1": sample["macro_f1"],
        }
    from backend.ui.evaluation_table_sources import result_source
    path, origin, status = result_source(
        provider, mode, sources or {}, batch=st.session_state.get("batch_evaluation", True))
    if path is None:
        return None
    results = load_results(path)
    if (not compatible_results(provider, results) or not results
            or all(result.get("error") for result in results)):
        return None
    # Automated success requires every expected ticket and no provider errors.
    if (origin in ("original sweep", "cloud recovery", "local recovery", "verified server final import")
            and (len(results) != {"smoke":45, "validation":180, "final":1800}.get(mode)
                 or any(result.get("error") for result in results))):
        return None
    return {
        "results": results,
        "scores": per_category_scores(results),
        "accuracy": accuracy(results),
        "macro_f1": macro_f1(results),
    }


def display_model(value):
    """Remove evaluation metadata from a recorded model identifier for display only."""
    value = str(value or "Unbekannt")
    parts = value.split(":")
    if len(parts) > 1 and parts[0] in {"gemini", "openai", "local"}:
        value = parts[1]
    return value


def model_label(provider, results=None):
    if provider not in PROVIDERS:
        entry = next(v for v in configured_versions() if v["provider"] == provider)
        return entry["short"] + " · nicht unterstützt"
    method = PROVIDERS[provider]
    if results:
        models = sorted({display_model(row.get("model_version")) for row in results})
        name = ", ".join(models)
    else:
        from backend.evaluation.evaluate import load_env, DEFAULT_MODEL, DEFAULT_OPENAI_MODEL
        engine = method["provider"]
        from backend.llms.local import DEFAULT_LOCAL_MODEL
        default = DEFAULT_LOCAL_MODEL if engine == "local" else (DEFAULT_MODEL if engine == "gemini" else DEFAULT_OPENAI_MODEL)
        name = method.get("model") or load_env().get("LOCAL_LLM_MODEL" if engine == "local" else engine.upper() + "_MODEL", default)

    return name + " · " + str(method.get("prompt_version", "V1"))


def comparison_label(version, measured):
    data = measured.get(version["key"])
    return model_label(version["provider"], data["results"] if data else None)


def version_table_html(measured, versions=None, selected_method_id=None):
    """Baut die Vergleichstabelle als HTML.

    Zeilen sind Kategorien, je Version eine Spaltengruppe mit
    Precision, Recall und F1. Unten Macro-F1 und Accuracy.
    """
    versions = VERSIONS if versions is None else versions
    categories = []
    for data in measured.values():
        for category in data["scores"]:
            if category not in categories:
                categories.append(category)
    if not categories:
        from backend.core.categories import DATASET_CATEGORIES
        categories = list(DATASET_CATEGORIES)
    categories.sort()

    head_top = ['<th class="ev-corner">Kategorie</th>']
    head_sub = []
    for version in versions:
        key = version["key"]
        is_selected = key == selected_method_id
        highlighted = " ev-selected-model" if is_selected else ""
        head_top.append(
            f'<th colspan="3" class="ev-group{highlighted}" '
            f'style="background:{version["tint"]};'
            f'color:{version["ink"]}">{escape(comparison_label(version, measured))}</th>'
        )
        for metric in ("P", "R", "F1"):
            head_sub.append(
                f'<th class="ev-sub" '
                f'style="background:{version["tint"]}">{metric}</th>'
            )

    body = []
    for category in categories:
        cells = [f'<td class="ev-name">{escape(category)}</td>']
        for version in versions:
            data = measured.get(version["key"])
            score = data["scores"].get(category) if data else None
            for key in ("precision", "recall", "f1"):
                if score is None:
                    cells.append('<td class="ev-empty">–</td>')
                else:
                    strong = ' ev-strong' if key == "f1" else ''
                    cells.append(
                        f'<td class="ev-value{strong}">'
                        f'{score[key]:.2f}</td>'
                    )
        body.append("<tr>" + "".join(cells) + "</tr>")

    for label, key, fmt in (
        ("Macro-F1", "macro_f1", "{:.2f}"),
        ("Accuracy", "accuracy", "{:.0%}"),
    ):
        cells = [f'<td class="ev-name ev-strong">{label}</td>']
        for version in versions:
            data = measured.get(version["key"])
            if data is None:
                cells.append('<td colspan="3" class="ev-empty">–</td>')
            else:
                cells.append(
                    f'<td colspan="3" class="ev-total" '
                    f'style="background:{version["tint"]}">'
                    f'{fmt.format(data[key])}</td>'
                )
        body.append('<tr class="ev-summary">' + "".join(cells) + "</tr>")

    # Feste Spaltenbreiten, damit jede Version gleich breit ist -
    # unabhaengig davon, ob sie Zahlen oder nur Striche enthaelt.
    value_columns = len(versions) * 3
    colgroup = (
        '<colgroup><col style="width:190px">'
        + '<col style="width:82px">' * value_columns
        + "</colgroup>"
    )

    return (
        TABLE_STYLE
        + '<div class="ev-table-scroll" role="region" aria-label="Modellvergleich" tabindex="0">'
        + f'<table class="ev-table" style="min-width:{190 + 246 * len(versions)}px">'
        + colgroup
        + "<thead><tr>"
        + "".join(head_top)
        + '</tr><tr><th class="ev-corner"></th>'
        + "".join(head_sub)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def version_chart(measured):
    """Balkendiagramm Accuracy und Macro-F1 je Version."""
    # Alle Versionen kommen auf die Achse, auch die ungemessenen.
    # Sie bekommen keinen Wert, damit sichtbar ist: da kommt noch was.
    rows = []
    pending = []
    for version in VERSIONS:
        data = measured.get(version["key"])
        if data is None:
            pending.append({"Version": comparison_label(version, measured), "Hinweis": "offen"})
            rows.append({
                "Version": comparison_label(version, measured),
                "Kennzahl": "Accuracy",
                "Wert": None,
            })
            rows.append({
                "Version": comparison_label(version, measured),
                "Kennzahl": "Macro-F1",
                "Wert": None,
            })
            continue
        rows.append({
            "Version": comparison_label(version, measured),
            "Kennzahl": "Accuracy",
            "Wert": round(data["accuracy"], 2),
        })
        rows.append({
            "Version": comparison_label(version, measured),
            "Kennzahl": "Macro-F1",
            "Wert": round(data["macro_f1"], 2),
        })
    frame = pd.DataFrame(rows)
    axis_order = [comparison_label(version, measured) for version in VERSIONS]
    order = ["Accuracy", "Macro-F1"]
    base = alt.Chart(frame).encode(
        x=alt.X(
            "Version:N",
            title=None,
            sort=axis_order,
            scale=alt.Scale(domain=axis_order),
            axis=alt.Axis(labelAngle=0, labelFontSize=12),
        ),
        xOffset=alt.XOffset("Kennzahl:N", sort=order),
        y=alt.Y(
            "Wert:Q",
            title=None,
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        ),
        tooltip=[
            alt.Tooltip("Version:N"),
            alt.Tooltip("Kennzahl:N"),
            alt.Tooltip("Wert:Q", format=".2f"),
        ],
    )
    bars = base.mark_bar(
        size=46,
        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4,
    ).encode(
        color=alt.Color(
            "Kennzahl:N",
            sort=order,
            scale=alt.Scale(
                domain=order,
                range=[COLOR_ACCURACY, COLOR_MACRO_F1],
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
    )
    labels = base.mark_text(
        dy=-9, fontSize=12, color="#52514e",
    ).encode(text=alt.Text("Wert:Q", format=".2f"))

    targets = pd.DataFrame([
        {
            "Ziel": TARGET_ACCURACY,
            "Text": f"Ziel Accuracy {TARGET_ACCURACY:.2f}",
            "Farbe": COLOR_ACCURACY,
        },
        {
            "Ziel": TARGET_MACRO_F1,
            "Text": f"Ziel Macro-F1 {TARGET_MACRO_F1:.2f}",
            "Farbe": COLOR_MACRO_F1,
        },
    ])
    rules = alt.Chart(targets).mark_rule(
        strokeDash=[5, 4], strokeWidth=1.5, opacity=0.8,
    ).encode(
        y=alt.Y("Ziel:Q"),
        color=alt.Color("Farbe:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Text:N", title="Zielwert")],
    )
    rule_labels = alt.Chart(targets).mark_text(
        align="left", dx=6, dy=-6, fontSize=10, opacity=0.9,
    ).encode(
        y=alt.Y("Ziel:Q"),
        text=alt.Text("Text:N"),
        color=alt.Color("Farbe:N", scale=None, legend=None),
    )
    layers = [bars, labels, rules, rule_labels]

    if pending:
        waiting = alt.Chart(pd.DataFrame(pending)).mark_text(
            fontSize=11, opacity=0.5, angle=270,
        ).encode(
            x=alt.X("Version:N", sort=axis_order,
                    scale=alt.Scale(domain=axis_order)),
            y=alt.value(230),
            text=alt.Text("Hinweis:N"),
        )
        layers.append(waiting)

    return alt.layer(*layers).properties(height=320)


PROMPT_BOX = (
    'white-space:pre-wrap;word-break:break-word;background:#ffffff;'
    'color:#111827;border:1px solid #e5e7eb;border-radius:6px;'
    'padding:0.75rem;margin:0;font-size:0.82rem;line-height:1.6;'
    'font-family:ui-monospace,SFMono-Regular,Menlo,monospace'
)
PROMPT_REMOVED = (
    'background:#fdebeb;color:#b22d2d;text-decoration:line-through;'
    'border-radius:3px;padding:0 2px'
)
PROMPT_ADDED = (
    'background:#e8f5ec;color:#22784a;font-weight:600;'
    'border-radius:3px;padding:0 2px'
)
PROMPT_VERSIONS = ("V1", "V2", "V3")


def prompt_texts(version):
    """Die unterschiedlichen Texte einer Version, je Text die Anbieter.

    Die Versionen sind anbieterunabhaengig gedacht. Steht fuer Gemini
    und OpenAI derselbe Text, erscheint er nur einmal. Leere Eintraege
    gelten als noch nicht definiert.
    """
    from backend.core.categories import CATEGORY_GUIDANCE
    from backend.evaluation.evaluate import load_env
    from backend.llms.gemini import configured_categories
    from backend.llms.prompts import PROMPTS, render_prompt

    categories = configured_categories(load_env().get("LLM_CATEGORIES", ""))
    found = {}
    for provider in ("openai", "gemini", "local"):
        template = PROMPTS.get(version, "")
        if isinstance(template, str) and template.strip():
            text = render_prompt(
                version, provider, categories, category_guidance=CATEGORY_GUIDANCE,
            )
            found.setdefault(text, []).append(provider)
    return found


def prompt_baseline(version):
    """Die zuletzt davor definierte Version als Vergleichsgrundlage.

    V2 wird gegen V1 verglichen, V3 gegen V2. Ist die direkte
    Vorgaengerin noch leer, wird die naechste davor genommen. Gibt es
    keine, entfaellt der Vergleich.
    """
    index = PROMPT_VERSIONS.index(version)
    for earlier in reversed(PROMPT_VERSIONS[:index]):
        texts = list(prompt_texts(earlier))
        if texts:
            return earlier, texts[0]
    return None, ""


def prompt_words(text):
    """Woerter samt folgendem Leerraum, damit der Umbruch erhalten bleibt."""
    return re.findall(r"\S+\s*", text)


def prompt_diff_html(old, new):
    """Wortweiser Vergleich: rot durchgestrichen raus, gruen rein."""
    before, after = prompt_words(old), prompt_words(new)
    matcher = difflib.SequenceMatcher(None, before, after)
    parts = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(escape("".join(before[i1:i2])))
            continue
        if tag in ("replace", "delete"):
            gone = escape("".join(before[i1:i2]))
            parts.append(f'<span style="{PROMPT_REMOVED}">{gone}</span>')
        if tag in ("replace", "insert"):
            fresh = escape("".join(after[j1:j2]))
            parts.append(f'<span style="{PROMPT_ADDED}">{fresh}</span>')
    return f'<pre style="{PROMPT_BOX}">{"".join(parts)}</pre>'


def render_prompts():
    """Je Prompt-Version eine aufklappbare Karte mit dem echten Text.

    Der Text wird bei jedem Durchlauf frisch aus backend/llms/prompts.py
    gelesen und nicht zwischengespeichert. Nach einem Neuladen des
    Dashboards steht hier also immer der aktuelle Stand. Ab der
    zweiten Version kommt ein Vergleich zur Vorgaengerin dazu.
    """
    st.caption(
        "Verwendete Prompts – ohne diese Angabe ist ein Ergebnis "
        "nicht nachvollziehbar."
    )
    for version in PROMPT_VERSIONS:
        found = prompt_texts(version)
        with st.expander(f"Prompt {version}", expanded=False):
            if not found:
                st.markdown("_Noch nicht definiert_")
                continue
            st.caption("Vollständiger Text")
            for current, providers in found.items():
                if len(found) > 1:
                    st.caption(" / ".join(sorted(providers)))
                st.html(
                    f'<pre style="{PROMPT_BOX}">'
                    f'{escape(current)}</pre>'
                )
            earlier, baseline = prompt_baseline(version)
            if earlier is None:
                st.caption("Ausgangsversion – kein Vergleich möglich.")
                continue
            st.caption(f"Änderungen gegenüber {earlier}")
            st.html(prompt_diff_html(baseline, list(found)[0]))


def available_matrix_versions(mode, sources=None):
    """Verfahren, zu denen es fuer diesen Modus eine Ergebnisdatei gibt.

    Nur gemessene Laeufe stehen zur Auswahl. Durch den gemeinsamen
    Modus und dieselbe Batch-Einstellung liegt beiden Matrizen
    zwangslaeufig dieselbe Ticket-Stichprobe zugrunde.
    """
    batch = st.session_state.get("batch_evaluation", True)
    from backend.ui.evaluation_table_sources import result_source
    return [
        key for key in PROVIDERS
        if key in {v["provider"] for v in VERSIONS}
        and result_source(key, mode, sources or {}, batch=batch)[0] is not None
    ]


def default_matrix_pair(options):
    """Zwei aufeinanderfolgende Prompt-Versionen desselben Anbieters.

    Gibt es kein solches Paar, werden die beiden zuletzt gemessenen
    Verfahren genommen.
    """
    for later in reversed(options):
        method = PROVIDERS[later]
        version = method.get("prompt_version")
        name = method.get("provider")
        if not version or version not in PROMPT_VERSIONS:
            continue
        index = PROMPT_VERSIONS.index(version)
        if index == 0:
            continue
        earlier = later.rsplit("-", 1)[0] + "-" + PROMPT_VERSIONS[index - 1].lower()
        if earlier in options:
            return earlier, later
    if len(options) >= 2:
        return options[-2], options[-1]
    return options[0], options[0]


def render_matrix_comparison(mode, sources=None):
    """Zwei Confusion-Matrizen desselben Datensatzes untereinander.

    Zur Auswahl stehen alle Verfahren, auch die noch nicht gemessenen -
    so ist sichtbar, was spaeter dazukommt. Streamlit kann einzelne
    Eintraege nicht sperren, deshalb sind sie beschriftet. Eine noch
    nicht gemessene Version zeigt dieselbe Tabelle mit lauter Nullen,
    damit das Vergleichsbild von Anfang an steht.
    """
    st.subheader("Confusion-Matrix")
    st.caption(
        "Zeilen: richtige Kategorie, Spalten: Antwort des Modells. "
        "Die Diagonale zeigt die richtigen Antworten. "
        "[FEHLER] bedeutet: Die Anfrage an das Modell ist "
        "fehlgeschlagen."
    )
    options = [v["provider"] for v in VERSIONS]
    from backend.evaluation.rollback_reference import has_mode, metric
    measured = ([key for key in options if metric(mode,key)]
                if has_mode(mode) else available_matrix_versions(mode, sources))
    batch = st.session_state.get("batch_evaluation", True)
    from backend.ui.evaluation_table_sources import result_source

    def rows_of(key):
        if key not in PROVIDERS or missing_prompt_message(key):
            return []
        path, _, status = result_source(key, mode, sources or {}, batch=batch)
        rows = load_results(path) if path is not None else []
        if status == "completed" and len(rows) != {"smoke":45, "validation":180, "final":1800}.get(mode):
            return []
        return rows if compatible_results(key, rows) else []

    def matrix_of(key):
        item = metric(mode, key) if has_mode(mode) else None
        if item is not None:
            # Render the same original confusion-matrix layout, but from
            # aggregate counts instead of importing individual ticket records.
            counts = item["confusion"]
            labels = sorted(item["scores"])
            extra = sorted({k for row in counts.values() for k in row} - set(labels))
            return pd.DataFrame.from_dict(counts, orient="index").reindex(
                index=labels, columns=labels+extra, fill_value=0).fillna(0).astype(int)
        rows = rows_of(key)
        return confusion_matrix(rows) if rows else None

    def label_of(key):
        rows = rows_of(key) if not has_mode(mode) else []
        label = model_label(key, rows)
        return label if rows or metric(mode, key) else label + " · noch nicht gemessen"

    defaults = default_matrix_pair(measured) if measured else (options[0], options[-1])
    for title, default, side in (("Vorherige Version", defaults[0], "left"),
                                 ("Neue Version", defaults[1], "right")):
        key = st.selectbox(title, options=options, index=options.index(default),
                           format_func=label_of, key=f"matrix_{side}_{mode}")
        matrix = matrix_of(key)
        if matrix is None:
            st.info("Nicht unterstützt – kein Evaluation-Adapter." if key not in PROVIDERS
                    else "Noch nicht gemessen – keine Confusion-Matrix verfügbar.")
            continue
        st.dataframe(matrix.style.apply(matrix_styles, axis=None), width="stretch")


def render_version_comparison(mode=None, selected_provider=None, sources=None):
    """Vergleichstabelle und Entwicklungsdiagramm der Versionen."""
    from backend.ui.evaluation_table_sources import source_index
    sources = source_index() if sources is None else sources
    # Historical results belong inside the ORIGINAL V1/V2/V3 tables.
    # No separate chart/table is added and live model selection stays at three.
    versions = comparison_versions()
    archived = archived_comparison_metrics(mode, versions)
    measured = dict(archived)
    for version in versions:
        if version["key"] not in measured:
            data = version_metrics(version, mode, sources)
            if data is not None:
                measured[version["key"]] = data

    missing = [comparison_label(v, measured) for v in versions if v["key"] not in measured]

    st.subheader("Ergebnisse pro Kategorie und Version")
    from backend.evaluation.rollback_reference import has_mode as has_reference_mode
    if archived:
        st.caption("Archivierte Original-Messungen aus validierten CSV-Dateien; "
                   "keine neuen Tests und keine Änderung der aktiven Modellauswahl.")
    elif has_reference_mode(mode):
        st.caption("Archivierte GPT-4.1-Referenz vom 24.11.2026 · je eine "
                   "Messung für V1, V2 und V3 · nur aggregierte Kennzahlen "
                   "(keine neuen Tests der Rollback-Branches).")
    st.caption(
        "P = Precision, R = Recall. Werte zwischen 0 und 1, "
        "Bestwert 1.00."
    )
    for prompt in ("V1", "V2", "V3"):
        group = [v for v in versions if PROVIDERS.get(v["provider"], {}).get("prompt_version") == prompt]
        st.markdown(f"### {prompt}")
        st.html(version_table_html(
            measured, group,
            selected_method_id=selected_provider))
    if missing:
        st.caption(
            "Ohne Messung (angezeigtes Modell ist konfiguriert): " + ", ".join(missing)
            + ". Sobald eine Version eine Ergebnisdatei hat, füllen "
            "sich Tabelle und Diagramm von selbst."
        )

    st.divider()

    render_prompts()

    st.divider()

    render_matrix_comparison(mode, sources)

    st.divider()

    st.subheader("Entwicklung im Vergleich")
    st.caption(
        "Accuracy = Trefferquote. "
        "Macro-F1 = durchschnittliches F1 über alle Kategorien."
    )
    st.altair_chart(version_chart(measured), width="stretch")


def main():
    global VERSIONS
    VERSIONS = configured_versions()
    st.set_page_config(
        page_title="Evaluation – Ticket-Klassifikator",
        page_icon="📊",
        layout="wide",
    )

    provider, mode, prompt_missing = render_sidebar()
    from backend.ui.evaluation_table_sources import source_index, result_source
    sources = source_index()
    if prompt_missing:
        st.title("Ticket-Klassifikator – Evaluation")
        st.info(prompt_missing)
        render_version_comparison(mode, selected_provider=provider, sources=sources)
        return

    path, origin, run_status = result_source(
        provider, mode, sources, batch=st.session_state.get("batch_evaluation", True))
    if path is None:
        st.title("Ticket-Klassifikator – Evaluation")
        from backend.evaluation.rollback_reference import has_mode
        if has_mode(mode):
            st.caption("Die vollständigen historischen Einzeltickets wurden nicht "
                       "importiert. Die bestehenden V1/V2/V3-Tabellen zeigen "
                       "darunter ausschließlich die archivierten aggregierten Werte.")
        else:
            st.warning(
                f"Für \"{model_label(provider)}\" mit der Quelle "
                f"\"{MODES[mode]['label']}\" gibt es noch keine Ergebnisse. "
                "Bitte links auf \"Evaluation neu ausführen\" klicken."
            )
        render_version_comparison(mode, selected_provider=provider, sources=sources)
        return

    results = load_results(path)
    if not results:
        st.warning("Die Ergebnisdatei ist leer.")
        return

    if not compatible_results(provider, results):
        st.warning("Die gespeicherte Messung gehört zu einem anderen Modell oder Prompt. Keine Kennzahlen werden dieser Auswahl zugeordnet.")
        render_version_comparison(mode, selected_provider=provider, sources=sources)
        return

    render_header(results, provider, path, mode)
    if origin == "verified server final import":
        st.caption("Quelle: verifizierter finaler Server-Testimport. "
                   "Frühere lokale Fehlversuche bleiben in der Testhistorie erhalten. "
                   "Für diese importierten CSV-Ergebnisse liegen keine Observation-Anfragedaten vor.")
    if all(result.get("error") for result in results):
        st.error("Keine gültigen Vorhersagen: Alle Anfragen sind fehlgeschlagen. Accuracy und F1 sind nicht auswertbar.")
        # A 503 is Google-side unavailability, not a model-quality measurement.
        if (PROVIDERS[provider].get("model") == "gemini-3.1-flash-lite"
                and all("HTTP 503" in str(row.get("error", "")) for row in results)):
            st.warning(
                "Gemini 3.1 Flash-Lite ist derzeit bei Google überlastet (HTTP 503). "
                "Das Modell ist korrekt konfiguriert, aber Google liefert aktuell "
                "keine Vorhersagen. Ein erneuter Test ist erst bei verfügbarer API sinnvoll. "
                "Gemini 3.5 und vorhandene Ergebnisse bleiben unverändert."
            )
        st.subheader("Anfragefehler")
        from collections import Counter
        st.dataframe([{"Fehler": error, "Tickets": count}
                      for error, count in Counter(r.get("error") for r in results).items()],
                     width="stretch")
        render_version_comparison(mode, selected_provider=provider, sources=sources)
        st.subheader("Alle Tickets")
        st.dataframe(for_display(results), width="stretch")
        return
    render_kpis(results)
    st.divider()

    render_version_comparison(mode, selected_provider=provider)
    st.divider()

    st.subheader("Alle Tickets")
    st.dataframe(for_display(results), width="stretch")

    st.subheader("Fehlklassifikationen")
    errors = misclassifications(results)
    if errors:
        st.dataframe(for_display(errors), width="stretch")
    else:
        st.info("Keine Fehlklassifikationen.")

    render_backlog()


def render_backlog():
    """Offene Ideen, die bewusst noch nicht umgesetzt sind."""
    st.divider()
    with st.expander("Mögliche Erweiterungen (noch nicht umgesetzt)"):
        st.markdown(BACKLOG)


if __name__ == "__main__":
    main()
