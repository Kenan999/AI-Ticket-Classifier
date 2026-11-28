import math
from time import sleep
"""Evaluation des Ticket-Klassifikators am Bitext-Datensatz.

Ground Truth sind die Labels aus data/processed/ - sie sind die
Richtlinie. Die Antwort des Klassifikators wird dafuer in ein Label
uebersetzt. Gemessen werden Accuracy, Precision, Recall und Macro-F1.

Drei Modi, jeder mit fester Stichprobe (Seed 42):
    1. smoke       5 pro Label aus validation.csv - laeuft die Messung?
    2. validation  20 pro Label aus validation.csv - Prompts vergleichen
    3. final       alle Tickets aus test.csv - unabhaengige Abnahme

Jede Kombination aus Modus und Verfahren schreibt in eine eigene CSV
unter results/evaluation/, zum Beispiel smoke_v0.csv.

Das Backend und der Datensatz werden nur gelesen, nie veraendert.

Starten aus dem Projekt-Root:
    python3 -m backend.evaluation.evaluate                        # smoke
    python3 -m backend.evaluation.evaluate --mode validation
    python3 -m backend.evaluation.evaluate --mode final
    python3 -m backend.evaluation.evaluate --provider gemini
"""

import argparse
import csv
import os
from backend.environment_config import ENV_PATH, project_settings, apply_project_env
apply_project_env()
from time import monotonic
from backend.evaluation.cancel import EvaluationCancelled


class EvaluationFailed(RuntimeError):
    """A test stopped because one provider request exhausted its retries."""

from pathlib import Path

import pandas as pd

from backend.core.categories import dataset_label_for, CATEGORY_GUIDANCE
from backend.evaluation.baseline import predict_ticket
from backend.data.data_loader import load_dataset
from backend.llms.gemini import (
    DEFAULT_MODEL,
    LLMError,
    classify_with_gemini,
    configured_categories,
)

from backend.llms.openai import DEFAULT_OPENAI_MODEL, classify_with_openai
from backend.evaluation.config import RETRY_BUDGET_SECONDS, REQUEST_INTERVAL_SECONDS
from backend.llms.prompts import DEFAULT_PROMPT_VERSION, PROMPTS, PROVIDER_NAMES, render_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "evaluation"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Auswertungs-Modi. "per_label" ist die Zahl der Tickets, die pro
# Datensatz-Label gezogen wird; None bedeutet "alle nehmen".
MODES = {
    "smoke": {
        "label": "Rauchtest",
        "file": "validation.csv",
        "per_label": 5,
    },
    "validation": {
        "label": "Prompt-Validierung",
        "file": "validation.csv",
        "per_label": 20,
    },
    "final": {
        "label": "Endabnahme",
        "file": "test.csv",
        "per_label": None,
    },
}

# Fester Seed, damit jeder Lauf und jeder Teamrechner dieselbe
# Stichprobe zieht.
SAMPLE_SEED = 42

# Verfahren, die gemessen werden koennen. Jedes schreibt in eine eigene
# Datei, damit ein Lauf nie das Ergebnis des anderen ueberschreibt.
BASELINE = "baseline"
GEMINI = "gemini"
LOCAL = "local"
PROVIDERS = {
    BASELINE: {"label": "Regeln (V0)", "suffix": "v0"},
    LOCAL: {"label": "Local model", "suffix": "local", "provider": LOCAL, "prompt_version": DEFAULT_PROMPT_VERSION},
    GEMINI: {
        "label": "Gemini (Standard)",
        "suffix": "gemini",
        "provider": GEMINI,
        "prompt_version": DEFAULT_PROMPT_VERSION,
    },
    **{
        f"{provider}-{version.lower()}": {
            "label": f"{PROVIDER_NAMES[provider]} (Prompt {version})",
            "suffix": f"{provider}_{version.lower()}",
            "provider": provider,
            "prompt_version": version,
        }
        for version, prompts in PROMPTS.items()
        for provider in PROVIDER_NAMES
    },
}

# Explicit local-model methods keep comparison columns stable when the shared
# interactive model changes. Existing aliases remain backwards compatible.
from backend.llms.local_catalog import CATALOG
for item in CATALOG:
    for version in PROMPTS:
        key = f"local-{item['id']}-{version.lower()}"
        PROVIDERS[key] = {
            "label": f"{item['label']} (Prompt {version})",
            "suffix": f"local_{version.lower()}",
            "provider": LOCAL, "prompt_version": version, "model": item["model"],
        }

# Cloud methods are also model-pinned: a new UI choice cannot overwrite the
# existing default model's CSV, and a run keeps its model across retries.
from backend.llms.local_catalog import model_configs
from backend.llms.registry import default_model as registered_default_model


def cloud_method_id(provider, model):
    return provider + "-" + "".join(ch for ch in model.lower() if ch.isalnum())


# Pin the legacy default labels to their actual models as well. Without this,
# an unrelated GEMINI_MODEL/OPENAI_MODEL override could write another model's
# predictions into the default model's historical CSV filename.
for engine in ("gemini", "openai"):
    for version in PROMPTS:
        PROVIDERS[f"{engine}-{version.lower()}"]["model"] = registered_default_model(engine)
PROVIDERS[GEMINI]["model"] = registered_default_model(GEMINI)

for engine in ("gemini", "openai"):
    for definition in model_configs(engine):
        model = definition["model"]
        if model == registered_default_model(engine):
            continue
        for version in PROMPTS:
            key = cloud_method_id(engine, model) + "-" + version.lower()
            PROVIDERS[key] = {
                "label": f"{model} (Prompt {version})",
                "suffix": (engine + "_" + "".join(ch if ch.isalnum() else "_" for ch in model)
                           + "_" + version.lower()),
                "provider": engine,
                "prompt_version": version, "model": model,
            }


# Evaluation reads these keys from the same backend/.env.
ENV_KEYS = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "EVALUATION_RETRY_BUDGET_SECONDS",
    "EVALUATION_BATCH_TIMEOUT_SECONDS",
    "EVALUATION_REQUEST_INTERVAL_SECONDS",
    "LLM_TIMEOUT_SECONDS",
    "LLM_CATEGORIES",
    "LOCAL_LLM_MODEL",
    "LOCAL_LLM_ENDPOINT",
    "LOCAL_LLM_TIMEOUT_SECONDS",
)

FIELDNAMES = [
    "ticket_nr",
    "ticket_id",
    "text",
    "expected",
    "predicted",
    "confidence",
    "model_version",
    "prompt_version",
    "correct",
    "error",
]


def load_env(path=ENV_PATH):
    """Read the one project .env; explicit process environment has precedence."""
    values = project_settings(path, keys=ENV_KEYS)
    from backend.llms.registry import model_configuration
    for item in model_configuration(values)["llms"]:
        values[item["model_environment_variable"]] = item["model"]
    return values


def mode_number(mode):
    """Platz des Modus in der Reihenfolge: smoke 1, final 3."""
    return list(MODES).index(mode) + 1


def results_path(provider, mode, *, batch=False, model=None):
    """Ergebnisdatei: je Verfahren und Modus eine eigene.

    Beispiel: smoke + Regeln -> results/evaluation/01_smoke_v0.csv.
    Die fuehrende Nummer sorgt dafuer, dass die Dateien im Ordner in
    der Reihenfolge der Modi stehen. So ueberschreibt kein Lauf das
    Ergebnis eines anderen.
    """
    method = PROVIDERS[provider]
    suffix = method["suffix"]
    if method.get("provider") == LOCAL:
        from backend.llms.local.config import configured_model
        fixed_model = method.get("model")
        if fixed_model and model and fixed_model != model:
            raise ValueError("Evaluation method and model do not match")
        selected_model = fixed_model or model or configured_model()
        item = next((item for item in CATALOG if item["model"] == selected_model), None)
        if item is None:
            raise ValueError("Unknown local evaluation model")
        if item["id"] != "qwen3":
            suffix += "_" + item["id"]
    if batch and provider != BASELINE:
        suffix += "_batch_v1"
    return RESULTS_DIR / f"{mode_number(mode):02d}_{mode}_{suffix}.csv"


def category_to_label():
    """App-Kategorie -> Datensatz-Label, aus dem Backend gelesen.

    Gemessen wird in den Labels des Datensatzes, denn die sind unsere
    Richtlinie. Der Klassifikator antwortet aber in Kategorien, also
    muss seine Antwort uebersetzt werden.

    Die Zuordnung wird nicht hier gepflegt, sondern aus Kenans
    dataset_label_for gelesen.
    """
    mapping = {}
    for category in configured_categories(""):
        label = dataset_label_for(category)
        if label:
            mapping[category] = label
    return mapping


def to_dataset_label(category, mapping=None):
    """Antwort des Klassifikators als Datensatz-Label.

    Ausgaben ohne gueltiges Datensatz-Label bekommen ihren Namen in Klammern. So ist in der Auswertung
    sichtbar, was der Klassifikator wirklich geantwortet hat, und es
    zaehlt zugleich als falsch, weil es kein Label des Datensatzes ist.
    """
    mapping = mapping if mapping is not None else category_to_label()
    return mapping.get(category, f"[{category}]")


def load_mode_tickets(mode, seed=SAMPLE_SEED):
    """Tickets eines Modus aus dem Datensatz ziehen.

    Ground Truth ist das Label des Datensatzes, unveraendert. Es wird
    kein Label weggelassen - alle 9 werden gemessen. Je Label werden
    "per_label" Zeilen gezogen (None = alle). Die CSV bleibt unberuehrt.

    Gibt (tickets, info) zurueck.
    """
    if mode not in MODES:
        raise ValueError(f"Unbekannter Modus: {mode}")

    settings = MODES[mode]
    path = DATA_DIR / settings["file"]
    data = load_dataset(path)

    # Vor dem Ziehen sortieren: so haengt die Stichprobe nicht an der
    # Zeilenreihenfolge der Datei, sondern nur an Datei, Anzahl und Seed.
    data = data.sort_values("ticket_id")

    per_label = settings["per_label"]
    drawn = data
    if per_label is not None:
        parts = []
        for _, group in data.groupby("label", sort=True):
            take = min(per_label, len(group))
            parts.append(group.sample(n=take, random_state=seed))
        drawn = pd.concat(parts).sort_values("ticket_id")

    tickets = [
        {
            "ticket_id": row.ticket_id,
            "text": row.text,
            "expected": row.label,
        }
        for row in drawn.itertuples(index=False)
    ]

    labels = sorted(data["label"].unique())
    reachable = set(category_to_label().values())
    info = {
        "mode": mode,
        "label": settings["label"],
        "file": settings["file"],
        "per_label": per_label,
        "tickets": len(tickets),
        "rows_in_file": len(data),
        "labels": labels,
        "labels_unreachable": [
            name for name in labels if name not in reachable
        ],
        "seed": seed,
    }
    return tickets, info


def classify_ticket(text, provider=BASELINE, env=None):
    """Klassifiziert einen Text mit dem gewaehlten Verfahren.

    Gibt (category, confidence, model_version, error) zurueck.
    Bei einem Provider-Fehler steht in error der Grund und die Kategorie
    ist "FEHLER" - es wird NICHT heimlich auf die Regeln zurueckgefallen,
    sonst waere das Ergebnis eine Mischung aus beiden Verfahren.
    """
    method = PROVIDERS[provider]
    if provider == BASELINE:
        prediction = predict_ticket(text)
        return prediction.category, prediction.confidence, prediction.model_version, ""

    env = dict(env if env is not None else load_env())
    if method.get("model"):
        engine_name = method["provider"]
        env["LOCAL_LLM_MODEL" if engine_name == LOCAL else engine_name.upper() + "_MODEL"] = method["model"]
    name = method["provider"]
    if name == "local":
        from backend.llms.local import classify_with_local, DEFAULT_LOCAL_MODEL
        try:
            prediction = classify_with_local(text, categories=configured_categories(env.get("LLM_CATEGORIES", "")), model=env.get("LOCAL_LLM_MODEL", DEFAULT_LOCAL_MODEL), endpoint=env.get("LOCAL_LLM_ENDPOINT"), timeout=float(env.get("LOCAL_LLM_TIMEOUT_SECONDS", "30")), observation_source="evaluation", prompt_version=method["prompt_version"])
            return prediction.category, prediction.confidence, prediction.model_version, ""
        except (LLMError, ValueError, OverflowError) as exc:
            return "FEHLER", 0.0, "local:" + env.get("LOCAL_LLM_MODEL", DEFAULT_LOCAL_MODEL), type(exc).__name__
    if name == "openai":
        adapter, default_model = classify_with_openai, DEFAULT_OPENAI_MODEL
    else:
        adapter, default_model = classify_with_gemini, DEFAULT_MODEL

    prefix = name.upper()
    key_name = f"{prefix}_API_KEY"
    api_key = env.get(key_name, "").strip()
    if not api_key:
        raise RuntimeError(f"{key_name} fehlt in der Umgebung oder in backend/.env.")

    try:
        categories = configured_categories(env.get("LLM_CATEGORIES", ""))
        prompt_version = method["prompt_version"]
        prompt_options = {"prompt_version": prompt_version}
        if name == GEMINI:
            prompt_options["instructions"] = render_prompt(
                prompt_version, name, categories,
                category_guidance=CATEGORY_GUIDANCE,
            )
        prediction = adapter(
            text,
            api_key=api_key,
            categories=categories,
            model=env.get(f"{prefix}_MODEL", default_model),
            timeout=float(env.get("LLM_TIMEOUT_SECONDS", "8")),
            retry_budget=float(env.get("EVALUATION_RETRY_BUDGET_SECONDS", RETRY_BUDGET_SECONDS)),
            **prompt_options,
        )
    except (LLMError, ValueError, OverflowError) as exc:
        # Nie den Tickettext oder den Key mit ausgeben.
        return ("FEHLER", 0.0, f"{name}:" + env.get(f"{prefix}_MODEL", default_model), str(exc))
    return (prediction.category, prediction.confidence,
            prediction.model_version, "")


def run_evaluation(tickets, provider=BASELINE, *, batch=False, progress=None, environment=None,
                   mode=None, cancel_requested=None, fail_fast=False, request_outcome=None):
    """Run with one frozen model and one observation group, including direct CLI use."""
    from backend.observation.tracing import _run, observed_call, run_scope
    method = PROVIDERS[provider]
    env = {} if provider == BASELINE else dict(environment if environment is not None else load_env())
    if method.get("model"):
        engine_name = method["provider"]
        env["LOCAL_LLM_MODEL" if engine_name == LOCAL else engine_name.upper() + "_MODEL"] = method["model"]
    if batch and method.get("provider") in ("openai", "gemini"):
        # Share the install lock with AI Operations; both entry points are idempotent.
        from backend.observation.integration import _install_lock
        from backend.evaluation import batching
        with _install_lock:
            if not getattr(batching.request_batch, "_observation_wrapped", False):
                batching.request_batch = observed_call(batching.request_batch)
    engine = method.get("provider")
    model_key = "LOCAL_LLM_MODEL" if engine == LOCAL else str(engine).upper() + "_MODEL"
    if engine == LOCAL:
        from backend.llms.local.config import configured_model, configured_endpoint
        env.setdefault(model_key, configured_model())
        env.setdefault("LOCAL_LLM_ENDPOINT", configured_endpoint())
    elif engine in ("openai", "gemini"):
        env.setdefault(model_key, DEFAULT_OPENAI_MODEL if engine == "openai" else DEFAULT_MODEL)
    metadata = {"method": provider, "prompt_version": method.get("prompt_version"),
                "model": env.get(model_key), "run_kind": "loop" if len(tickets) > 1 else "single",
                "ticket_count": len(tickets), "batch": batch}

    def execute(state):
        if state is not None:
            state.setdefault("ticket_ids", [ticket.get("ticket_id") for ticket in tickets])
            for key, value in metadata.items():
                state.setdefault("metadata", {}).setdefault(key, value)
        from backend.evaluation import history
        archive_id = history.start(provider, method, env, batch, tickets, state, mode)
        archive_token = history.active_run.set(archive_id)
        try:
            result = _run_evaluation(tickets, provider=provider, batch=batch, progress=progress,
                                    environment=env, archive_id=archive_id,
                                    cancel_requested=cancel_requested, fail_fast=fail_fast,
                                    request_outcome=request_outcome)
        except EvaluationFailed as exc:
            history.finish(archive_id, "failed", str(exc)[:240])
            raise
        except EvaluationCancelled:
            history.finish(archive_id, "cancelled", "User requested stop")
            raise
        except BaseException as exc:
            history.finish(archive_id, "interrupted" if not isinstance(exc, Exception) else "failed", type(exc).__name__)
            raise
        else:
            history.finish(archive_id, "completed_with_errors" if any(r.get("error") for r in result) else "completed")
            return result
        finally:
            history.active_run.reset(archive_token)
            history.capture_requests(archive_id, state)

    state = _run.get()
    if state is not None or provider == BASELINE:
        return execute(state)
    # Do not recurse: disabled recording deliberately returns no state.
    with run_scope("evaluation", **metadata) as state:
        return execute(state)


def _run_evaluation(tickets, provider=BASELINE, *, batch=False, progress=None, environment=None,
                    archive_id=None, cancel_requested=None, fail_fast=False,
                    request_outcome=None):
    """Misst alle Tickets mit dem gewaehlten Verfahren.

    Ground Truth ist das Label des Datensatzes, die Antwort des
    Klassifikators wird dafuer in ein Label uebersetzt.
    """
    env = {} if provider == BASELINE else dict(environment if environment is not None else load_env())
    if PROVIDERS[provider].get("model"):
        engine_name = PROVIDERS[provider]["provider"]
        env["LOCAL_LLM_MODEL" if engine_name == LOCAL else engine_name.upper() + "_MODEL"] = PROVIDERS[provider]["model"]
    prompt_version = PROVIDERS[provider].get("prompt_version", "")
    mapping = category_to_label()
    interval = 0 if provider == BASELINE else float(env.get("EVALUATION_REQUEST_INTERVAL_SECONDS", REQUEST_INTERVAL_SECONDS))
    if not math.isfinite(interval) or not 0 <= interval <= 600:
        raise ValueError("Evaluation request interval must be between 0 and 600 seconds")
    def checkpoint():
        if cancel_requested is not None and cancel_requested():
            raise EvaluationCancelled("Evaluation cancelled")

    def cancellable_pause(seconds):
        # Normal CLI runs retain their exact historical sleep behavior.
        if cancel_requested is None:
            sleep(seconds)
            return
        deadline = monotonic() + seconds
        while True:
            checkpoint()
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            sleep(min(0.2, remaining))

    checkpoint()
    batched = None
    if batch and provider != BASELINE:
        if PROVIDERS[provider].get("provider") == LOCAL:
            from backend.evaluation.local_batch import run
        else:
            from backend.evaluation.batching import run
        arguments = {"progress": progress}
        if fail_fast:
            arguments["stop_on_error"] = True
        if request_outcome is not None:
            arguments["request_outcome"] = request_outcome
        batched = iter(run(tickets, PROVIDERS[provider], env, cancellable_pause, **arguments))
    results = []
    for ticket in tickets:
        checkpoint()
        if batched is None and results and interval:
            cancellable_pause(interval)
        checkpoint()
        category, confidence, model_version, error = (next(batched) if batched is not None else classify_ticket(
            ticket["text"], provider=provider, env=env,
        ))
        predicted = to_dataset_label(category, mapping)
        results.append({
            "ticket_id": ticket.get("ticket_id", ""),
            "text": ticket["text"],
            "expected": ticket["expected"],
            "predicted": predicted,
            "confidence": confidence,
            "model_version": model_version,
            "prompt_version": prompt_version,
            "correct": predicted == ticket["expected"],
            "error": error,
        })
        if archive_id is not None:
            from backend.evaluation.history import append
            append(archive_id, len(results) - 1, results[-1])
        if progress is not None and batched is None:
            progress({"completed": len(results), "total": len(tickets),
                      "batches": len(tickets), "requests": len(results),
                      "retries": 0, "errors": sum(bool(row["error"]) for row in results),
                      "metadata_requests": 0, "limits_source": "single-ticket requests"})
        if request_outcome is not None and batched is None:
            request_outcome({"number": len(results),
                             "status": "failed" if error else "success",
                             "tickets": 1, "attempts": None,
                             **({"error": str(error)[:200]} if error else {})})
        if fail_fast and error:
            raise EvaluationFailed(
                "Test stopped after a failed request: " + str(error)[:200]
            )
    checkpoint()
    return results


def accuracy(results):
    """Anteil richtiger Vorhersagen, Wert zwischen 0.0 und 1.0."""
    if not results:
        return 0.0
    correct = sum(1 for result in results if result["correct"])
    return correct / len(results)


def per_category_scores(results):
    """Precision, Recall und F1 je Kategorie als Dictionary.

    TP: richtig erkannt. FP: falsch in diese Kategorie gesteckt.
    FN: gehoert hierher, wurde aber anders einsortiert.

    Gewertet werden nur Kategorien, die in der Ground Truth vorkommen.
    Eine Antwort ohne gueltiges Datensatz-Label zaehlt als Fehler
    bei der erwarteten Kategorie und bekommt keine eigene Zeile. Sonst wuerde der
    Macro-F1 ueber erfundene Klassen gemittelt.
    """
    categories = {result["expected"] for result in results}

    scores = {}
    for category in sorted(categories):
        true_positive = sum(
            1 for result in results
            if result["expected"] == category
            and result["predicted"] == category
        )
        false_positive = sum(
            1 for result in results
            if result["predicted"] == category
            and result["expected"] != category
        )
        false_negative = sum(
            1 for result in results
            if result["expected"] == category
            and result["predicted"] != category
        )

        predicted_total = true_positive + false_positive
        expected_total = true_positive + false_negative
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / expected_total if expected_total else 0.0
        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        scores[category] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": expected_total,
        }
    return scores


def macro_f1(results):
    """Mittelwert der F1-Werte aller Kategorien, ungewichtet."""
    scores = per_category_scores(results)
    if not scores:
        return 0.0
    return sum(score["f1"] for score in scores.values()) / len(scores)


def misclassifications(results):
    """Nur die falsch einsortierten Tickets."""
    return [
        {
            "text": result["text"],
            "expected": result["expected"],
            "predicted": result["predicted"],
            "confidence": result["confidence"],
        }
        for result in results if not result["correct"]
    ]


def save_results(results, path):
    """Schreibt eine Zeile pro Ticket als CSV und gibt den Pfad zurueck.

    Der Zielordner wird angelegt, falls er noch nicht existiert.
    Eine vorhandene Datei wird ueberschrieben, damit immer der
    aktuelle Stand drin steht.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for number, result in enumerate(results, start=1):
            writer.writerow({
                "ticket_nr": number,
                "ticket_id": result.get("ticket_id", ""),
                "text": result["text"],
                "expected": result["expected"],
                "predicted": result["predicted"],
                "confidence": result["confidence"],
                "model_version": result["model_version"],
                "prompt_version": result.get("prompt_version", ""),
                "correct": result["correct"],
                "error": result.get("error", ""),
            })
    return path


def print_metrics(results):
    """Kennzahlen-Block und Fehlklassifikationen ausgeben."""
    correct = sum(1 for result in results if result["correct"])
    share = accuracy(results)

    print("=" * 60)
    print(f"Tickets:   {len(results)}")
    print(f"Richtig:   {correct}")
    print(f"Accuracy:  {share:.2f} ({share * 100:.0f} %)")
    print(f"Macro-F1:  {macro_f1(results):.2f}")
    print()

    print("Pro Kategorie:")
    for category, score in per_category_scores(results).items():
        print(
            f"   {category:<12} "
            f"Precision {score['precision']:.2f}  "
            f"Recall {score['recall']:.2f}  "
            f"F1 {score['f1']:.2f}  "
            f"(n={score['support']})"
        )
    print()

    errors = misclassifications(results)
    if not errors:
        print("Fehlklassifikationen: keine")
        return
    print(f"Fehlklassifikationen: {len(errors)}")
    for error in errors:
        print(f"   Text:       {error['text']}")
        print(f"   Erwartet:   {error['expected']}")
        print(f"   Vorhersage: {error['predicted']}")
        print()


def parse_args(argv=None):
    """Liest Verfahren und Modus von der Kommandozeile."""
    parser = argparse.ArgumentParser(
        description="Misst den Ticket-Klassifikator.",
    )
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default="local",
        help="Regeln, Standard-Gemini oder ein versionierter Gemini-/OpenAI-Prompt",
    )
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        default="smoke",
        help=(
            "Datenquelle. smoke = 5 pro Label (Standard), "
            "validation = 20 pro Label, beide aus validation.csv. "
            "final = alle Tickets aus test.csv"
        ),
    )
    parser.add_argument("--single", action="store_true",
                        help="Send one ticket per request instead of grouped batches")
    return parser.parse_args(argv)


def print_sample_info(info):
    """Woher die Tickets kommen und was weggelassen wurde."""
    print(f"Datenquelle: {info['file']} ({info['rows_in_file']} Zeilen)")
    if info["per_label"] is None:
        print("Stichprobe:  alle Tickets der messbaren Labels")
    else:
        print(
            f"Stichprobe:  {info['per_label']} pro Label, "
            f"Seed {info['seed']}"
        )
    print(f"Tickets:     {info['tickets']}")
    print(
        f"Labels:      {len(info['labels'])} - "
        f"{', '.join(info['labels'])}"
    )
    if info["labels_unreachable"]:
        print(
            "Unerreichbar: "
            f"{', '.join(info['labels_unreachable'])} - der "
            "Klassifikator hat keine Kategorie dafuer und kann sie "
            "nie treffen"
        )
    print()


def main(argv=None):
    args = parse_args(argv)
    provider, mode = args.provider, args.mode
    print(f"Verfahren: {PROVIDERS[provider]['label']}")
    print(f"Modus:     {MODES[mode]['label']} ({mode})")
    print()

    tickets, info = load_mode_tickets(mode)
    print_sample_info(info)

    run_environment = load_env()
    if PROVIDERS[provider].get("model"):
        run_environment["LOCAL_LLM_MODEL"] = PROVIDERS[provider]["model"]
    results = run_evaluation(tickets=tickets, provider=provider, batch=not args.single, environment=run_environment, mode=mode)

    # Einzelne Tickets nur bei kleinen Laeufen ausgeben, sonst
    # verschwinden die Kennzahlen in hunderten Zeilen.
    if len(results) <= 10:
        for number, result in enumerate(results, start=1):
            mark = "OK " if result["correct"] else "FALSCH"
            print(f"{mark} Ticket {number}")
            print(f"   Text:       {result['text']}")
            print(f"   Erwartet:   {result['expected']}")
            print(f"   Vorhersage: {result['predicted']}")
            print(f"   Confidence: {result['confidence']}")
            print(f"   Modell:     {result['model_version']}")
            if result["error"]:
                print(f"   Fehler:     {result['error']}")
            print()

    print_metrics(results)

    path = save_results(results, results_path(provider, mode, batch=not args.single, model=run_environment.get("LOCAL_LLM_MODEL")))
    print()
    print(f"Gespeichert: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
