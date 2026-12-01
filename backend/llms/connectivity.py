"""Standalone read-only model availability checks for classification-only rollback.

Connectivity verifies advertised model metadata, not actual inference quality.
No dependency on the removed customer chat, RAG, or user data.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from backend.llms.local.config import configured_endpoint
from backend.llms.local_catalog import selection_options
from backend.llms.openai.config import openai_api_key
from backend.llms.model_test_control import is_stopped


def _metadata(url, headers=None):
    try:
        with urlopen(Request(url, headers=headers or {}), timeout=3.5) as response:
            if response.status < 200 or response.status >= 300:
                return None
            raw = response.read(131073)
            if len(raw) > 131072:
                return None
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, TypeError):
        return None


def _local_url():
    try:
        p = urlsplit(configured_endpoint())
        if (p.scheme != "http" or p.hostname not in ("localhost", "127.0.0.1")
                or not p.port or p.username or p.password
                or p.path != "/v1/chat/completions"):
            return None
        return f"http://{p.hostname}:{p.port}/v1/models"
    except ValueError:
        return None


def statuses(models=None):
    """Read-only metadata check; caller may limit the classification model set."""
    models = selection_options() if models is None else list(models)
    openai_key = openai_api_key()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    keys = {"openai": openai_key, "gemini": gemini_key}
    local = (_metadata(_local_url()) if _local_url()
             and any(item["provider"] == "local" for item in models) else None)
    local_ids = None
    if isinstance(local, dict) and isinstance(local.get("data"), list):
        local_ids = {
            entry.get("id") for entry in local["data"]
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }

    def check(item):
        provider, model = item["provider"], item["model"]
        if provider == "local":
            if not item.get("installed"):
                status = "not_installed"
            elif local_ids is None:
                status = "disconnected"
            elif model in local_ids:
                status = "connected"
            else:
                status = "not_served"
        elif is_stopped(item["id"]):
            # Distinguish a user-imposed local block from true cloud connectivity.
            status = "test_stopped"
        elif not keys[provider]:
            status = "not_configured"
        else:
            name = quote(model, safe="._-")
            if provider == "openai":
                data = _metadata("https://api.openai.com/v1/models/" + name,
                                 {"Authorization": "Bearer " + keys[provider]})
                valid = isinstance(data, dict) and data.get("id") == model
            else:
                data = _metadata("https://generativelanguage.googleapis.com/v1beta/models/" + name,
                                 {"x-goog-api-key": keys[provider]})
                valid = isinstance(data, dict) and data.get("name") == "models/" + model
            status = "connected" if valid else "unverified"
        return {"id": item["id"], "provider": provider, "model": model,
                "label": item["label"], "status": status}

    with ThreadPoolExecutor(max_workers=5) as executor:
        checked = list(executor.map(check, models))
    providers = []
    for key, title in (("openai", "OpenAI"), ("gemini", "Gemini"), ("local", "Local")):
        entries = [m for m in checked if m["provider"] == key]
        if any(m["status"] == "connected" for m in entries):
            status = "connected"
        elif any(m["status"] == "unverified" for m in entries):
            status = "unverified"
        elif key != "local" and not keys[key]:
            status = "not_configured"
        else:
            status = "disconnected"
        providers.append({"id": key, "label": title, "status": status})
    return {"check_type": "model_metadata_only", "models": checked, "providers": providers}
