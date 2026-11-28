"""One model-parameter fingerprint; never predicts accuracy or latency.

A percentage here means only position in that control's declared UI range.
Missing overrides are displayed as *preview starting points*, not measured or
universal provider defaults.
"""
from math import log1p

from backend.llms.inference import SPECS, capabilities

LABELS = {
    "temperature": "Temperature",
    "max_output_tokens": "Max output tokens",
    "top_p": "Top-p",
    "top_k": "Top-k",
    "min_p": "Min-p",
    "presence_penalty": "Presence penalty",
    "frequency_penalty": "Frequency penalty",
    "repetition_penalty": "Repetition penalty",
    "seed": "Seed",
    "stop": "Stop sequences",
}

# UI starting points for a missing override; actual task defaults can differ.
STARTING_POINTS = {
    "temperature": 0.0,
    "max_output_tokens": 256,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "seed": 0,
    "stop": [],
}


def supported_parameters(provider, model):
    statuses = capabilities(provider, model)
    return [param for param in SPECS if statuses.get(param) == "supported"]


def starting_value(param, config):
    saved = config.get("inference", {})
    if param in saved:
        return saved[param]
    if param == "temperature":
        return config.get("runtime", {}).get("default_temperature", 0.0)
    if param == "max_output_tokens":
        return config.get("runtime", {}).get("default_max_tokens", 256)
    return STARTING_POINTS[param]


def allowed_range(param, provider, config):
    _kind, low, high = SPECS[param]
    if param == "max_output_tokens" and provider == "local":
        high = config["runtime"]["max_output_tokens"]
    return low, high


def normalized(param, value, provider, config):
    """A chart position, not model performance or calibration."""
    low, high = allowed_range(param, provider, config)
    if param == "stop":
        number = len(value) if isinstance(value, list) else 0
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        number = value
    else:
        number = low
    if high <= low:
        return 0.
    portion = max(0., min(high - low, number - low))
    # Log position makes practical token budgets and top-k changes visible,
    # despite an otherwise extremely wide supported range.
    if param in ("max_output_tokens", "top_k", "seed"):
        return 100. * log1p(portion) / log1p(high - low)
    return 100. * portion / (high - low)


def format_value(param, value):
    if param == "stop":
        if not value:
            return "none"
        return f"{len(value)} stop string" + ("s" if len(value) != 1 else "")
    if param in ("seed", "max_output_tokens", "top_k"):
        return f"{int(value):,}"
    return f"{float(value):.2f}".rstrip("0").rstrip(".") if isinstance(value, (float, int)) else str(value)


def parameter_rows(provider, model, config, draft):
    """Build one row per supported control with saved/draft distinction."""
    saved = config.get("inference", {})
    rows = []
    for param in supported_parameters(provider, model):
        reference = saved.get(param, starting_value(param, config))
        new_value = draft.get(param, starting_value(param, config))
        is_changed = reference != new_value
        saved_text = (format_value(param, reference)
                      if param in saved else "not overridden")
        preview_text = format_value(param, new_value)
        rows.append({
            "parameter": param, "label": LABELS[param],
            "saved_pct": normalized(param, reference, provider, config),
            "preview_pct": normalized(param, new_value, provider, config),
            "range_min": 0, "range_max": 100, "value_column": 106,
            "saved_display": saved_text, "preview_display": preview_text,
            "text_label": (preview_text + "  ◂ preview"
                           if is_changed else preview_text),
            "status": ("Changed in preview" if is_changed else
                       "Saved override" if param in saved else
                       "UI starting point · not overridden"),
            "changed": is_changed,
            "supported_range": f"{allowed_range(param, provider, config)[0]}–{allowed_range(param, provider, config)[1]}",
            "model": model,
        })
    return rows


def model_comparison_rows(models, selected, selected_draft):
    """One scatter-series for every model's supported inference controls.

    Saved overrides remain distinct from UI starting points. Only the selected
    model receives the live unsaved preview. No evaluation scores are calculated.
    """
    from backend.llms.inference import definition

    result = []
    selected_key = (selected["provider"], selected["model"])
    for model in models:
        provider, model_name = model["provider"], model["model"]
        _, config = definition(provider, model_name)
        if config is None:
            continue
        active = (provider, model_name) == selected_key
        draft = (selected_draft if active else
                 {name: config.get("inference", {}).get(name, starting_value(name, config))
                  for name in supported_parameters(provider, model_name)})
        for row in parameter_rows(provider, model_name, config, draft):
            result.append({
                **row,
                "label": provider.title() + " · " + model["label"],
                "parameter_label": LABELS[row["parameter"]],
                "selected": active,
            })
    return result
