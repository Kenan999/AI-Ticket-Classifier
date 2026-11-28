"""Shared local model configuration for all application features."""
import os
from ..local_catalog import selected
DEFAULT_LOCAL_ENDPOINT="http://127.0.0.1:18642/v1/chat/completions"
def configured_model():
    return os.environ.get("LOCAL_LLM_MODEL", "").strip() or selected()["model"]
def configured_endpoint():
    return os.environ.get("LOCAL_LLM_ENDPOINT", "").strip() or selected()["endpoint"]
