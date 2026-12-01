"""Read-only evidence for the existing two LLM Configuration charts.

V3 Final classification accuracy is taken from the recorded 1,800-ticket
exports. Saved concurrency tests are separate HTTP measurements: their time
and success rate must never be substituted for V3 accuracy or batch latency.
No inference is executed and neither source is modified here.
"""
from __future__ import annotations

import csv
from contextlib import closing
from functools import lru_cache
from math import isfinite
from pathlib import Path
import json
import sqlite3

from backend.llm_usage_comparison.concurrency_benchmark import database_path, fingerprint
from backend.llms.inference import definition

PROJECT = Path(__file__).resolve().parents[2]
EVALUATION = PROJECT / "results" / "evaluation"
# Local, Git-ignored *aggregate-only* copy of the archived operational tests.
# No dependencies on other worktrees after import, and no ticket contents.
ARCHIVED_HTTP = PROJECT / "results" / "llm_configuration_results" / "archived_operational_reference_20261128.json"
SWEEP = "sweeps/03f6d9bafd974bf3809ea810737be3c8"
LOCAL = "local_recovery_runs/f36003bd4ff74f9eb548576ce4d773c0"
RECOVERY = "recovery_runs/60d1424d343449af92b598b748914cfa"

# The canonical verified *Final V3* exports, never older backups or smoke runs.
V3_EXPORTS = {
    "gpt-4.1": f"{SWEEP}/final_openai-gpt41-v3_batch.csv",
    "gpt-4.1-mini": f"{RECOVERY}/final_openai-v3_batch.csv",
    "gemini-3.5-flash-lite": "03_final_gemini_v3_batch_v1.csv",
    "gemini-3.1-flash-lite": f"{SWEEP}/final_gemini-gemini31flashlite-v3_batch.csv",
    "qwen3": f"{SWEEP}/final_local-qwen3-v3_batch.csv",
    "gemma3": f"{LOCAL}/final_local-gemma3-v3_batch.csv",
    "phi4mini": f"{LOCAL}/final_local-phi4mini-v3_batch.csv",
    "llama32": f"{LOCAL}/final_local-llama32-v3_batch.csv",
}

# A matching accuracy count is not sufficient if the file belongs to another model.
V3_MODEL_VERSIONS = {
    "gpt-4.1": "openai:gpt-4.1:batch-v1",
    "gpt-4.1-mini": "openai:gpt-4.1-mini:batch-v1",
    "gemini-3.5-flash-lite": "gemini:gemini-3.5-flash-lite:batch-v1",
    "gemini-3.1-flash-lite": "gemini:gemini-3.1-flash-lite:batch-v1",
    "qwen3": "local:mlx-community/Qwen3-4B-Instruct-2507-4bit:batch-v1",
    "gemma3": "local:mlx-community/gemma-3-text-4b-it-4bit:batch-v1",
    "phi4mini": "local:mlx-community/Phi-4-mini-instruct-4bit:batch-v1",
    "llama32": "local:mlx-community/Llama-3.2-3B-Instruct-4bit:batch-v1",
}

LIVE_MODELS = {
    "gpt-4.1": ("openai", "gpt-4.1"),
    "gemini-3.5-flash-lite": ("gemini", "gemini-3.5-flash-lite"),
    "qwen3": ("local", "mlx-community/Qwen3-4B-Instruct-2507-4bit"),
}


@lru_cache(maxsize=32)
def _count_final_v3(path: str, mtime_ns: int, expected_version: str) -> tuple[int, int]:
    """Validate every prediction against its label and recorded correctness."""
    del mtime_ns  # Cache key invalidates after a file's modification time changes.
    total = correct = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"expected", "predicted", "correct", "prompt_version", "model_version"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError("Missing evaluation columns")
        version = None
        for row in reader:
            if row["prompt_version"] != "V3":
                raise ValueError("Not a V3 evaluation")
            if version is None:
                version = row["model_version"]
            if not version or row["model_version"] != version or version != expected_version:
                raise ValueError("Unexpected model or mixed model versions")
            flag = row["correct"].strip().lower()
            if flag not in {"true", "false", "1", "0"}:
                raise ValueError("Invalid correctness value")
            truth = row["expected"] == row["predicted"]
            if truth != (flag in {"true", "1"}):
                raise ValueError("Classification inconsistent with ground truth")
            correct += int(truth)
            total += 1
            if total > 1800:
                raise ValueError("Unexpected Final dataset size")
    if not total:
        raise ValueError("Empty Final dataset")
    return correct, total


def verified_v3_models(snapshot_models: list[dict], *, root: Path | None = None) -> dict:
    """Use validated V3 CSV counts, otherwise clearly identify the snapshot.

    A source mismatch is not quietly ignored: the actual CSV takes precedence
    in the in-memory chart payload, and a mismatch counter is reported.
    """
    root = EVALUATION if root is None else Path(root)
    items = []
    verified = changed = 0
    for original in snapshot_models:
        model = dict(original)
        relative = V3_EXPORTS.get(model["id"])
        model["evaluation_source"] = "snapshot"
        model["evaluation_filename"] = "phase_baselines.json"
        if relative:
            path = root / relative
            try:
                csv_correct, csv_total = _count_final_v3(
                    str(path), path.stat().st_mtime_ns, V3_MODEL_VERSIONS[model["id"]]
                )
                if csv_total != model["total"]:
                    raise ValueError("Unexpected dataset count")
            except (OSError, ValueError, UnicodeError, csv.Error):
                pass  # Offline dashboard: fall back to its labeled snapshot.
            else:
                verified += 1
                if csv_correct != model["correct"]:
                    changed += 1
                model.update(correct=csv_correct, total=csv_total,
                             acc3=csv_correct / csv_total,
                             evaluation_source="csv_v3_verified",
                             evaluation_filename=Path(relative).name)
        items.append(model)
    return {"models": items, "verified_count": verified,
            "snapshot_disagreements": changed, "total_count": len(items)}


def saved_http_runs(*, path: Path | None = None,
                    archive_path: Path | None = None) -> list[dict]:
    """Latest compatible HTTP trial per model/concurrency from both stores.

    The primary SQLite records take priority by timestamp. Archived run records
    are a locally retained, read-only aggregate export of older real tests,
    containing no ticket text or model response. No result is rewritten. A
    caller passing an explicit DB path does not auto-merge the user's archive.
    """
    database = database_path() if path is None else Path(path)
    archive = (Path(archive_path) if archive_path is not None else
               ARCHIVED_HTTP if path is None else None)
    if not database.is_file() and (archive is None or not archive.is_file()):
        return []
    current = {}
    for model_id, (provider, name) in LIVE_MODELS.items():
        _, config = definition(provider, name)
        if config:
            current[(provider, name)] = (model_id, fingerprint(config.get("inference", {})))
    columns = ("started_at", "provider", "model", "fingerprint", "settings_json",
               "concurrency", "requests", "succeeded", "errors", "wall_s",
               "mean_latency_s")
    rows = []
    if database.is_file():
        try:
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro",
                                         uri=True, timeout=2)) as db:
                rows.extend(db.execute(
                    "SELECT " + ",".join(columns) +
                    " FROM operational_load_runs ORDER BY started_at DESC,rowid DESC LIMIT 300"
                ).fetchall())
        except (sqlite3.Error, OSError):
            pass
    if archive is not None and archive.is_file():
        try:
            payload = json.loads(archive.read_text(encoding="utf-8"))
            if payload.get("format_version") != 1 or not isinstance(payload.get("records"), list):
                raise ValueError("Unsupported archive format")
            for item in payload["records"][:300]:
                if isinstance(item, dict) and all(key in item for key in columns):
                    rows.append(tuple(item[key] for key in columns))
        except (OSError, UnicodeError, ValueError, TypeError):
            pass
    # UTC ISO timestamps from both origins can be sorted lexicographically.
    # Older worktree records are only considered if there is no newer match.
    rows.sort(key=lambda row: row[0] if isinstance(row[0], str) else "", reverse=True)
    result, seen = [], set()
    for (when, provider, model, saved_fp, settings_json, concurrency,
         requests, succeeded, errors, wall, mean_latency) in rows:
        meta = current.get((provider, model))
        if meta is None or not isinstance(concurrency, int) or concurrency not in (1, 2, 3):
            continue
        model_id, current_fp = meta
        if saved_fp != current_fp:
            continue
        try:
            settings = json.loads(settings_json)
        except (TypeError, ValueError):
            continue
        if not isinstance(settings, dict) or fingerprint(settings) != saved_fp:
            continue
        if (not all(isinstance(v, int) and not isinstance(v, bool)
                    for v in (requests, succeeded, errors))
                or requests != concurrency or succeeded < 0 or errors < 0
                or succeeded + errors != requests
                or not isinstance(wall, (int, float)) or not isfinite(wall) or wall <= 0
                or not isinstance(mean_latency, (int, float))
                or not isfinite(mean_latency) or mean_latency < 0):
            continue
        key = (model_id, concurrency)
        if key in seen:
            continue
        seen.add(key)
        result.append({
            "model_id": model_id, "concurrency": concurrency,
            "requests": requests, "succeeded": succeeded, "errors": errors,
            "wall_s": wall, "mean_latency_s": mean_latency,
            "temperature": float(settings.get("temperature", 0.0)),
            "max_tokens": int(settings.get("max_output_tokens", 256)),
            "started_at": when,
        })
    return result
