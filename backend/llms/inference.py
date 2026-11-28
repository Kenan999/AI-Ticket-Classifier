"""Validated per-model inference overrides; absent values preserve call-site defaults."""
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
ROOT = Path(__file__).parent
SPECS = {
    "temperature": (float, 0, 2), "max_output_tokens": (int, 1, 32768),
    "top_p": (float, 0, 1), "top_k": (int, 0, 1000),
    "min_p": (float, 0, 1), "presence_penalty": (float, -2, 2),
    "frequency_penalty": (float, -2, 2),
    # Additional local MLX controls. 1.0 disables repetition penalty.
    "repetition_penalty": (float, 0.1, 2.0),
    "seed": (int, 0, 4294967295),
    "stop": (list, 0, 4),
}
SUPPORTED = {
    "openai": {"temperature", "max_output_tokens", "top_p", "presence_penalty", "frequency_penalty"},
    "gemini": {"temperature", "max_output_tokens", "top_p", "presence_penalty", "frequency_penalty"},
    "local": {"temperature", "max_output_tokens", "top_p", "top_k", "min_p",
              "repetition_penalty", "seed", "stop"},
}
def definition(provider, model):
    registry = json.loads((ROOT / "models.json").read_text())
    for entry in registry["llms"]:
        if entry["id"] == provider:
            for name in entry["model_configs"]:
                path = ROOT / name
                config = json.loads(path.read_text())
                if config["model"] == model:
                    return path, config
    return None, None

def capabilities(provider, model):
    _, config = definition(provider, model)
    return {name: ("unknown" if config is None else
                   "supported" if name in SUPPORTED.get(provider, set()) else
                   "unknown" if provider == "gemini" and name == "top_k" else "unsupported")
            for name in SPECS}

def validate(provider, model, values):
    _, config = definition(provider, model)
    if config is None or not isinstance(values, dict):
        raise ValueError("Unknown model or invalid inference settings")
    for name, value in values.items():
        if name not in SUPPORTED[provider]:
            raise ValueError("Unsupported inference parameter: " + name)
        kind, low, high = SPECS[name]
        if name == "stop":
            if (not isinstance(value, list) or not 0 <= len(value) <= 4
                    or any(not isinstance(s, str) or not s or len(s) > 128
                           for s in value)
                    or len(set(value)) != len(value)):
                raise ValueError("Invalid inference value: stop")
            continue
        if name == "max_output_tokens" and provider == "local":
            high = config["runtime"]["max_output_tokens"]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high
                or (kind is int and not isinstance(value, int))):
            raise ValueError("Invalid inference value: " + name)
    return dict(values)

def save(provider, model, values):
    values = validate(provider, model, values)
    path, config = definition(provider, model)
    previous = dict(config.get("inference", {}))
    if previous == values:
        return
    config["inference"] = values
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(config, out, indent=2); out.write("\n")
        temporary = Path(out.name)
    temporary.replace(path)
    # History is metadata-only and does not alter the saved inference payload.
    # If the audit store is unavailable, keep the already-saved configuration.
    try:
        from backend.llm_usage_comparison.configuration_history import record_change
        record_change(provider, model, previous, values)
    except (OSError, ValueError, ImportError) as exc:
        import logging
        logging.getLogger(__name__).warning("Inference settings were saved, but change history was unavailable: %s", exc)

def apply(provider, model, payload):
    """Return the actual transport payload; never insert app metadata into provider JSON."""
    _, config = definition(provider, model)
    values = validate(provider, model, config.get("inference", {})) if config else {}
    result = dict(payload)
    target = dict(payload.get("generationConfig", {})) if provider == "gemini" else result
    mapping = {"max_output_tokens": "maxOutputTokens", "top_p": "topP",
               "presence_penalty": "presencePenalty", "frequency_penalty": "frequencyPenalty"} if provider == "gemini" else {
               "max_output_tokens": "max_tokens" if provider == "local" else "max_completion_tokens"}
    for key, value in values.items():
        target[mapping.get(key, key)] = value
    if provider == "gemini": result["generationConfig"] = target
    return result

def requested(provider, model, payload):
    """Snapshot transport settings, without rereading mutable saved overrides."""
    target = payload.get("generationConfig", {}) if provider == "gemini" else payload
    keys = set(SPECS) | {"max_tokens", "max_completion_tokens", "maxOutputTokens", "topP", "presencePenalty", "frequencyPenalty", "responseMimeType", "response_format", "stream"}
    result = {k: v for k, v in target.items() if k in keys}
    if provider == "local":
        _, config = definition(provider, model)
        if config:
            runtime = config["runtime"]
            result.setdefault("temperature", runtime["default_temperature"])
            result.setdefault("max_tokens", runtime["default_max_tokens"])
            result["context_budget_tokens"] = runtime["context_budget_tokens"]
            for key, default in (("top_p", 0.0), ("top_k", 0), ("min_p", 0.0),
                                 ("repetition_penalty", 1.0), ("stop", [])):
                result.setdefault(key, default)
            # Unspecified seed is intentionally unknown, not inferred from dataset seed 42.
            result.setdefault("seed", None)
    return result
