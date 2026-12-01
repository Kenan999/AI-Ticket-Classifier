"""Select a classification model and run inference for a validated ticket."""
from dataclasses import dataclass
import os

from backend.core.categories import PredictionResult
from backend.llms import local_catalog
from backend.llms.gemini import DEFAULT_MODEL, configured_categories
from backend.llms.gemini.config import gemini_api_key
from backend.llms.local.config import configured_model as current_local_model
from backend.llms.openai import DEFAULT_OPENAI_MODEL
from backend.llms.openai.config import openai_api_key
from backend.llms.retry import LLMError


@dataclass(frozen=True)
class Classification:
    prediction: PredictionResult
    requested_provider: str
    provider: str
    fallback_used: bool


class ProviderNotConfigured(Exception):
    """The explicitly requested cloud provider has no configured key."""


class ProviderUnavailable(Exception):
    """The selected model or priority order could not produce a prediction."""


def _api_key(provider):
    if provider == "openai":
        return openai_api_key()
    if provider == "gemini":
        return gemini_api_key()
    return None


def _predict(text, provider, model, api_key, adapters):
    adapter = adapters[provider]
    if provider == "local":
        return adapter(
            text, categories=configured_categories(), model=model or current_local_model(),
            timeout=float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "30")),
        )
    if model is None:
        model = (os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL) if provider == "openai"
                 else os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    return adapter(
        text, api_key=api_key, categories=configured_categories(), model=model,
        timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "8")),
    )


def classify_ticket(text, *, provider, explicit_provider, model, priority, adapters, logger):
    order, active = priority
    if active and not explicit_provider:
        models = {entry["id"]: entry for entry in local_catalog.selection_options()}
        requested_provider = order[0]["provider"]
        for position, choice in enumerate(order, start=1):
            candidate = models[choice["model_id"]]
            candidate_provider = choice["provider"]
            if candidate_provider == "local" and not candidate["installed"]:
                logger.warning("Classification priority %d: local model not installed", position)
                continue
            if candidate_provider in ("openai", "gemini"):
                from backend.llms.model_test_control import is_stopped, record_blocked_attempt
                if is_stopped(choice["model_id"]):
                    record_blocked_attempt(candidate_provider, candidate["model"])
                    logger.warning("Classification priority %d: cloud model locally stopped for test",
                                   position)
                    continue
            api_key = _api_key(candidate_provider)
            if candidate_provider != "local" and not api_key:
                logger.warning("Classification priority %d: %s not configured", position, candidate_provider)
                continue
            try:
                prediction = _predict(text, candidate_provider, candidate["model"], api_key, adapters)
            except (LLMError, ValueError, OverflowError) as exc:
                logger.warning("Classification priority %d: %s unavailable (%s)",
                               position, candidate_provider, type(exc).__name__)
                continue
            if prediction is not None:
                # Trying a second model from the same provider also counts as fallback.
                return Classification(prediction, requested_provider, candidate_provider, position > 1)
        raise ProviderUnavailable("None of the priority models could classify the ticket")

    # Explicitly requested models never fall back; a locally blocked cloud
    # selection behaves like any other unavailable provider.
    if provider in ("openai", "gemini"):
        from backend.llms.model_test_control import is_stopped, record_blocked_attempt
        from backend.llms.local_catalog import selection_options
        stopped_choice = next((entry for entry in selection_options()
                               if entry["provider"] == provider
                               and entry["model"] == (model or
                                   (os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL) if provider == "openai"
                                    else os.getenv("GEMINI_MODEL", DEFAULT_MODEL)))), None)
        if stopped_choice is not None and is_stopped(stopped_choice["id"]):
            record_blocked_attempt(provider, stopped_choice["model"])
            raise ProviderUnavailable("Cloud model is intentionally stopped locally for a fallback test")
    api_key = _api_key(provider)
    if provider != "local" and not api_key:
        if explicit_provider:
            raise ProviderNotConfigured(provider)
        logger.warning("%s selected but key missing", provider)
    else:
        try:
            prediction = _predict(text, provider, model, api_key, adapters)
        except (LLMError, ValueError, OverflowError) as exc:
            if provider != "local":
                logger.warning("%s classification unavailable (%s)", provider, type(exc).__name__)
            if explicit_provider:
                if provider == "local":
                    raise ProviderUnavailable("Local model could not classify the ticket") from None
                raise ProviderUnavailable("Selected provider could not classify the ticket") from None
        else:
            if prediction is not None:
                return Classification(prediction, provider, provider, False)
    raise ProviderUnavailable("Selected model could not classify the ticket")
