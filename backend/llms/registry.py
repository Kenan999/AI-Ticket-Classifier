"""Shared, credential-free model registry for all LLM providers."""
import json
import os
from pathlib import Path


def model_configuration(environment=None):
    """Load model metadata and apply optional environment model overrides."""
    env = os.environ if environment is None else environment
    config = json.loads((Path(__file__).with_name("models.json")).read_text())
    for item in config["llms"]:
        from .local_catalog import model_configs
        definitions = model_configs(item["id"])
        item["models"] = definitions
        if item["id"] != "local":
            item["default_model"] = definitions[0]["model"]
        override = env.get(item["model_environment_variable"], "").strip()
        if item["id"] == "local":
            from .local_catalog import selected
            item["model"] = override or selected()["model"]
        else:
            item["model"] = override or item["default_model"]
    return config


def active_model_configuration(environment=None, selection_path=None):
    """Runtime model catalog: one chosen model per provider, without deleting history.

    All model definitions stay in models.json for archived evaluation readers.
    Only active definitions appear in new Configuration and Observation controls.
    """
    from .classification_selection import selected_options
    choices = selected_options(selection_path)
    allowed = {(entry["provider"], entry["model"]) for entry in choices}
    config = model_configuration(environment)
    for provider in config["llms"]:
        remaining = [model for model in provider["models"]
                     if (provider["id"], model["model"]) in allowed]
        provider["models"] = remaining
        if remaining:
            provider["default_model"] = remaining[0]["model"]
            if provider["model"] not in {entry["model"] for entry in remaining}:
                provider["model"] = remaining[0]["model"]
    config["llms"] = [provider for provider in config["llms"] if provider["models"]]
    return config


def default_model(provider):
    return next(item["default_model"] for item in model_configuration({})["llms"]
                if item["id"] == provider)



def validate_cloud_model(provider, model):
    """Require an exact, registered cloud model; never permit arbitrary identifiers."""
    if provider not in ('gemini', 'openai'):
        raise ValueError("Unknown cloud provider")
    from .local_catalog import model_configs
    if not isinstance(model, str) or model not in {x['model'] for x in model_configs(provider)}:
        raise ValueError("Unknown or unavailable cloud model")
    return model
