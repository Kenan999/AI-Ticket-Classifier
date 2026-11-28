"""Snapshot declared model provenance without inferring training history."""
import json
from pathlib import Path


def snapshot(provider, model):
    result = {
        "requested_model": model, "model_revision": None,
        "project_fine_tuning_status": "unknown", "base_model": None,
        "base_revision": None, "trained_model_version": None,
        "adapter_version": None, "training_run_id": None,
        "training_dataset_version": None, "training_settings": None,
        "evidence": "No matching model configuration",
    }
    root = Path(__file__).parent
    try:
        registry = json.loads((root / "models.json").read_text())
        entry = next(x for x in registry["llms"] if x["id"] == provider)
        for name in entry["model_configs"]:
            config = json.loads((root / name).read_text())
            if config["model"] != model:
                continue
            result["model_revision"] = config.get("revision")
            declared = config.get("fine_tuning", {})
            for key in result:
                if key in declared and key not in ("requested_model", "model_revision"):
                    result[key] = declared[key]
            if result["project_fine_tuning_status"] not in ("yes", "no", "unknown"):
                result["project_fine_tuning_status"] = "unknown"
            result["evidence"] = "Declared model configuration: " + name
            break
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        pass
    return result
