"""Deterministic, explicitly hypothetical ticket-level LLM what-if model.

No live providers, user history, prompts, databases, or configuration are read or
modified here. Coefficients are visual-planning assumptions, not empirical effects.
"""
from dataclasses import dataclass
from math import exp, sqrt
from pathlib import Path
import json


@dataclass(frozen=True)
class Controls:
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    max_output_tokens: int = 512
    adaptation: str = "No training"
    training_examples: int = 500
    epochs: int = 2
    sample_tickets: int = 300


# Entirely synthetic baseline profiles, not scores or measured comparisons.
_DEMO = {
    "gpt-4.1-mini": (0.855, 2.5, 0.027),
    "gpt-4.1": (0.877, 3.9, 0.021),
    "gemini-3.5-flash-lite": (0.844, 1.9, 0.033),
    "gemini-3.1-flash-lite": (0.823, 1.7, 0.041),
    "qwen3": (0.808, 5.8, 0.052),
    "gemma3": (0.797, 5.1, 0.057),
    "phi4mini": (0.786, 4.7, 0.061),
    "llama32": (0.782, 5.4, 0.064),
}
CAPABILITIES = {
    "openai": {"temperature", "top_p", "max_output_tokens"},
    "gemini": {"temperature", "top_p", "max_output_tokens"},
    "local": {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_output_tokens"},
}


def available_models(root=None, *, include_archived=False):
    custom_root = root is not None
    root = Path(root) if custom_root else Path(__file__).resolve().parents[1] / "llms"
    registry = json.loads((root / "models.json").read_text(encoding="utf-8"))
    result = []
    active = None
    if not custom_root and not include_archived:
        from backend.llms.classification_selection import selected_options
        active = {(item["provider"], item["model"]) for item in selected_options()}
    for provider in registry["llms"]:
        for relative_path in provider["model_configs"]:
            definition = json.loads((root / relative_path).read_text(encoding="utf-8"))
            if active is not None and (provider["id"], definition["model"]) not in active:
                continue
            result.append({
                "key": definition["id"] if provider["id"] == "local" else definition["model"],
                "label": definition.get("label") or definition["model"],
                "provider": provider["id"],
                "model": definition["model"],
                "revision": definition.get("revision"),
            })
    return result


def planning_interval(p, n):
    """Wilson-score interval using modeled p as hypothetical observed proportion.

    Interpretation: sample-size planning illustration, NOT a confidence interval
    derived from actual tickets.
    """
    n = max(1, int(n))
    z = 1.96
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    radius = z * sqrt((p*(1-p)+z*z/(4*n))/n)/denom
    return max(0.0, center-radius), min(1.0, center+radius)


def estimate(model, level, controls):
    """Simple deterministic scenario transformation; never a prediction guarantee."""
    key = model["key"]
    base_accuracy, base_latency, base_invalid = _DEMO.get(key, (0.8, 4.0, 0.05))
    accuracy = base_accuracy
    latency = base_latency
    invalid = base_invalid
    if level > 1:
        temp = controls.temperature
        # Classification needs a stable label; creative temperature has a penalty
        # here only because the demonstrator explicitly assumes one.
        accuracy -= 0.035 * temp**1.35
        if temp > 0:
            accuracy -= 0.024 * abs(controls.top_p - 0.92)
        if model["provider"] == "local":
            if temp > 0:
                accuracy -= 0.017 * max(0, 15 - controls.top_k) / 15
                accuracy -= 0.027 * max(0, controls.min_p - 0.04) / 0.26
            accuracy -= 0.028 * abs(controls.repetition_penalty - 1.0)
        if controls.max_output_tokens < 192:
            accuracy -= 0.022 * (192-controls.max_output_tokens)/128
            invalid += 0.026 * (192-controls.max_output_tokens)/128
        elif controls.max_output_tokens >= 512:
            invalid = max(0.005, invalid - 0.004)
        # Nominal token budget changes expected generation work, not measured time.
        latency *= 0.84 + 0.16 * sqrt(controls.max_output_tokens/512)
        if controls.adaptation != "No training":
            # Synthetic diminishing returns with a small overfitting assumption.
            saturation = 1.0 - exp(-controls.training_examples/800)
            gain = (0.047 if controls.adaptation == "Full fine-tuning" else 0.031)
            gain *= saturation * max(0.5, 1.0 - max(0, controls.epochs - 3)*0.12)
            accuracy += gain
            invalid = max(0.003, invalid - gain*0.18)
            if controls.adaptation == "Adapter fine-tuning":
                latency *= 1.025  # toy adapter overhead, not observed
    accuracy = max(0.01, min(0.99, accuracy))
    invalid = max(0.001, min(0.4, invalid + max(0, controls.temperature)*0.006 if level > 1 else invalid))
    # Review/escalation and provider failure are deliberately independent toy rates.
    human_review = max(0.035, min(0.55, 0.095 + (0.9-accuracy)*0.37 + invalid*0.65))
    provider_error = 0.009 + (0.003 if model["provider"] == "local" else 0.0)
    failed = min(0.99, invalid + provider_error)
    macro_f1 = max(0.01, accuracy - (0.027 + invalid*0.20))
    interval_low, interval_high = planning_interval(accuracy, controls.sample_tickets)
    return {
        "model": model["label"], "provider": model["provider"].title(), "level": level,
        "accuracy": accuracy, "macro_f1": macro_f1,
        "latency_s": latency, "p95_s": latency * 1.8 + 0.35,
        "schema_validity": 1-invalid, "error_rate": failed,
        "human_review_rate": human_review,
        "tokens": int(140 + 0.22 * min(controls.max_output_tokens if level > 1 else 512, 2048)),
        "tickets_per_hour": 3600 / latency, "low": interval_low, "high": interval_high,
        "sample_tickets": controls.sample_tickets, "data_status": "DEMO • not measured",
    }
