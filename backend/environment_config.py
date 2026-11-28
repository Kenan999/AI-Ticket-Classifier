"""Single developer-local environment file for Flask, Streamlit and evaluation.

Only backend/.env is read; no secrets are sourced from sibling
worktrees or committed examples. Explicit process environment always wins.
The shared model catalog is in backend/llms/models.json, not in this file.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / "backend" / ".env"

# Approved per-developer settings. The model catalog and taxonomy are shared.
ENV_KEYS = frozenset({
    "OPENAI_API_KEY", "GEMINI_API_KEY",
    "OPENAI_MODEL", "GEMINI_MODEL", "LOCAL_LLM_MODEL",
    "LOCAL_LLM_ENDPOINT", "LOCAL_LLM_TIMEOUT_SECONDS", "LOCAL_LLM_PORT",
    "LLM_PROVIDER", "LLM_TIMEOUT_SECONDS", "LLM_CATEGORIES",
    "BACKEND_PORT", "FRONTEND_ORIGINS", "REVIEW_CSV_PATH",
    "EVALUATION_RETRY_BUDGET_SECONDS", "EVALUATION_BATCH_TIMEOUT_SECONDS",
    "EVALUATION_REQUEST_INTERVAL_SECONDS",
    "EVALUATION_DB_PATH", "EVALUATION_SWEEP_DB_PATH",
    "EVALUATION_SWEEP_RESULTS_DIR",
    "OBSERVATION_DB_PATH", "OBSERVATION_CONFIG",
    "CLOUD_RECOVERY_STATUS_PATH", "LOCAL_RECOVERY_STATUS_PATH",
})
NAME_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")


def read_project_env(path: Path | None = None) -> dict[str, str]:
    """Read approved keys; leave the environment and shared files untouched."""
    location = ENV_PATH if path is None else Path(path)
    if not location.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in location.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = (piece.strip() for piece in line.split("=", 1))
        if key not in ENV_KEYS or not NAME_PATTERN.fullmatch(key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def project_settings(
    path: Path | None = None, *, environ=None, keys=None
) -> dict[str, str]:
    """Combine .env and the supplied process environment (process wins)."""
    allowed = ENV_KEYS if keys is None else ENV_KEYS.intersection(keys)
    values = {key: value for key, value in read_project_env(path).items()
              if key in allowed}
    source = os.environ if environ is None else environ
    values.update({key: source[key] for key in allowed if key in source})
    return values


def apply_project_env(path: Path | None = None) -> None:
    """Populate missing process variables before importing provider modules."""
    for key, value in read_project_env(path).items():
        # Empty example placeholders mean "not configured", not a credential.
        if value:
            os.environ.setdefault(key, value)
